pub mod bpe;
pub mod gpu;
pub mod model;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_fs::{FilePath, FsExt};

use crate::model::{
    AutoConfig, EvalResult, ExportInfo, FreezeParams, GenParams, Generation, ModelState, Progress,
    QaPair, TrainControl, TrainData, TrainParams,
};

const NO_MODEL: &str = "Модель ещё не обучена и не загружена";
const BUSY: &str = "Идёт обучение — сначала остановите его";
/// Максимум точек в `history`; при превышении она прореживается вдвое.
const HISTORY_LIMIT: usize = 2000;

#[derive(Default)]
pub struct AppState {
    pub model_state: Mutex<Option<ModelState>>,
    pub training: AtomicBool,
    pub control: Arc<TrainControl>,
    pub history: Mutex<Vec<Progress>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn snapshot(s: &ModelState) -> ModelState {
    ModelState {
        model: s.model.clone(),
        bpe: s.bpe.clone(),
        opt_m: s.opt_m.clone(),
        opt_t: s.opt_t,
        last_loss: s.last_loss,
    }
}

fn summary(s: &ModelState) -> Value {
    json!({
        "cfg": s.model.cfg,
        "vocabSize": s.bpe.vocab_size(),
        "paramsCount": s.model.count_params(),
        "lastLoss": s.last_loss,
    })
}

/// Добавляет точку, сохраняя равномерный шаг по всей истории.
/// `index` — номер точки с начала обучения, `stride` — текущий шаг прореживания.
/// Самая свежая точка всегда остаётся в конце, даже если не попадает в шаг.
fn push_history(history: &mut Vec<Progress>, progress: Progress, index: usize, stride: &AtomicUsize) {
    let step = stride.load(Ordering::Relaxed);
    // Предыдущая точка была временным «хвостом» — заменяем её новой.
    if index > 0 && (index - 1) % step != 0 {
        history.pop();
    }
    history.push(progress);

    if history.len() > HISTORY_LIMIT {
        let mut position = 0usize;
        history.retain(|_| {
            let keep = position % 2 == 0;
            position += 1;
            keep
        });
        stride.store(step * 2, Ordering::Relaxed);
    }
}

fn run_training(app: AppHandle, data: TrainData, params: TrainParams, prev: Option<ModelState>) {
    let state = app.state::<AppState>();
    let control = Arc::clone(&state.control);

    let seen = AtomicUsize::new(0);
    let stride = AtomicUsize::new(1);

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        model::train(&data, &params, prev.as_ref(), &control, |progress: Progress| {
            if progress.stage != "bpe" {
                let index = seen.fetch_add(1, Ordering::Relaxed);
                push_history(&mut lock(&state.history), progress.clone(), index, &stride);
            }
            let _ = app.emit("train-progress", &progress);
        })
    }))
    .unwrap_or_else(|_| Err("Внутренняя ошибка: поток обучения аварийно завершился".to_string()));

    let stopped = control.stop.load(Ordering::SeqCst);

    let result = match outcome {
        Ok(new_state) => {
            let mut info = summary(&new_state);
            *lock(&state.model_state) = Some(new_state);
            info["status"] = json!(if stopped { "stopped" } else { "success" });
            info["message"] = json!(if stopped {
                "Обучение остановлено"
            } else {
                "Обучение завершено"
            });
            info
        }
        Err(error) => json!({
            "status": if stopped { "stopped" } else { "error" },
            "message": error,
        }),
    };

    control.pause.store(false, Ordering::SeqCst);
    state.training.store(false, Ordering::SeqCst);
    let _ = app.emit("train-finished", result);
}

#[tauri::command(async)]
fn check_gpu() -> Result<String, String> {
    gpu::probe_gpu()
}

#[tauri::command(async)]
fn start_training(app: AppHandle, data: TrainData, params: TrainParams) -> Result<(), String> {
    let state = app.state::<AppState>();
    if state.training.swap(true, Ordering::SeqCst) {
        return Err("Обучение уже идёт".to_string());
    }

    state.control.stop.store(false, Ordering::SeqCst);
    state.control.pause.store(false, Ordering::SeqCst);
    *lock(&state.control.freeze) = None;
    lock(&state.history).clear();

    // Копия весов и состояния оптимизатора нужна только для продолжения обучения.
    let prev = if params.continue_training {
        lock(&state.model_state).as_ref().map(snapshot)
    } else {
        None
    };

    let worker_app = app.clone();
    std::thread::Builder::new()
        .name("training".to_string())
        .spawn(move || run_training(worker_app, data, params, prev))
        .map(|_| ())
        .map_err(|e| {
            state.training.store(false, Ordering::SeqCst);
            format!("Не удалось запустить поток обучения: {e}")
        })
}

#[tauri::command]
fn pause_training(state: State<'_, AppState>) -> bool {
    !state.control.pause.fetch_xor(true, Ordering::SeqCst)
}

#[tauri::command]
fn stop_training(state: State<'_, AppState>) {
    state.control.stop.store(true, Ordering::SeqCst);
    state.control.pause.store(false, Ordering::SeqCst);
}

#[tauri::command]
fn update_freeze(state: State<'_, AppState>, freeze: FreezeParams) {
    *lock(&state.control.freeze) = Some(freeze);
}

#[tauri::command(async)]
fn reset_model(state: State<'_, AppState>) -> Result<(), String> {
    let mut model_state = lock(&state.model_state);
    if state.training.load(Ordering::SeqCst) {
        return Err(BUSY.to_string());
    }
    *model_state = None;
    lock(&state.history).clear();
    Ok(())
}

#[tauri::command(async)]
fn generate_text(
    state: State<'_, AppState>,
    question: String,
    params: GenParams,
) -> Result<Generation, String> {
    let guard = lock(&state.model_state);
    let s = guard.as_ref().ok_or(NO_MODEL)?;
    Ok(model::generate(&s.model, &s.bpe, &question, &params))
}

#[tauri::command(async)]
fn auto_config(dataset: Vec<QaPair>, pre: bool) -> Result<AutoConfig, String> {
    model::auto_config(&dataset, pre)
}

#[tauri::command(async)]
fn eval_full(
    state: State<'_, AppState>,
    data: TrainData,
    mode: String,
    batch: usize,
) -> Result<EvalResult, String> {
    let guard = lock(&state.model_state);
    let s = guard.as_ref().ok_or(NO_MODEL)?;
    model::eval_full(&s.model, &s.bpe, &data, &mode, batch.max(1))
}

#[tauri::command(async)]
fn get_export_payload(
    state: State<'_, AppState>,
    bot: Value,
    quant: bool,
    data: TrainData,
) -> Result<(Value, ExportInfo), String> {
    let guard = lock(&state.model_state);
    let s = guard.as_ref().ok_or(NO_MODEL)?;
    s.build_export_payload(bot, quant, &data)
}

#[tauri::command(async)]
fn save_model_json(state: State<'_, AppState>) -> Result<String, String> {
    let guard = lock(&state.model_state);
    let s = guard.as_ref().ok_or(NO_MODEL)?;
    s.to_json()
}

#[tauri::command(async)]
fn load_model_json(state: State<'_, AppState>, json_str: String) -> Result<Value, String> {
    let loaded = ModelState::from_json(&json_str)?;
    let info = summary(&loaded);

    let mut model_state = lock(&state.model_state);
    if state.training.load(Ordering::SeqCst) {
        return Err(BUSY.to_string());
    }
    *model_state = Some(loaded);
    lock(&state.history).clear();
    Ok(info)
}

fn decode_cp1251(bytes: &[u8]) -> String {
    const HIGH: [char; 128] = [
        'Ђ','Ѓ','‚','ѓ','„','…','†','‡','€','‰','Љ','‹','Њ','Ќ','Ћ','Џ',
        'ђ','‘','’','“','”','•','–','—','\u{0098}','™','љ','›','њ','ќ','ћ','џ',
        '\u{00A0}','Ў','ў','Ј','¤','Ґ','¦','§','Ё','©','Є','«','¬','\u{00AD}','®','Ї',
        '°','±','І','і','ґ','µ','¶','·','ё','№','є','»','ј','Ѕ','ѕ','ї',
        'А','Б','В','Г','Д','Е','Ж','З','И','Й','К','Л','М','Н','О','П',
        'Р','С','Т','У','Ф','Х','Ц','Ч','Ш','Щ','Ъ','Ы','Ь','Э','Ю','Я',
        'а','б','в','г','д','е','ж','з','и','й','к','л','м','н','о','п',
        'р','с','т','у','ф','х','ц','ч','ш','щ','ъ','ы','ь','э','ю','я',
    ];
    bytes
        .iter()
        .map(|&b| if b < 128 { b as char } else { HIGH[(b - 128) as usize] })
        .collect()
}

#[tauri::command(async)]
fn load_model_file(
    app: AppHandle,
    state: State<'_, AppState>,
    path: FilePath,
) -> Result<Value, String> {
    if state.training.load(Ordering::SeqCst) {
        return Err(BUSY.to_string());
    }
    let json_str = app
        .fs()
        .read_to_string(path)
        .map_err(|e| format!("Не удалось прочитать файл весов: {e}"))?;
    let loaded = ModelState::from_json(&json_str)?;
    let info = summary(&loaded);

    let mut model_state = lock(&state.model_state);
    if state.training.load(Ordering::SeqCst) {
        return Err(BUSY.to_string());
    }
    *model_state = Some(loaded);
    lock(&state.history).clear();
    Ok(info)
}

#[tauri::command(async)]
fn read_text_file(app: AppHandle, path: FilePath) -> Result<(String, bool), String> {
    let bytes = app
        .fs()
        .read(path)
        .map_err(|e| format!("Не удалось прочитать файл: {e}"))?;
    match String::from_utf8(bytes) {
        Ok(text) => Ok((text, false)),
        Err(err) => Ok((decode_cp1251(err.as_bytes()), true)),
    }
}

#[tauri::command(async)]
fn get_model_status(state: State<'_, AppState>) -> Value {
    let mut status = match lock(&state.model_state).as_ref() {
        Some(s) => {
            let mut v = summary(s);
            v["trained"] = json!(true);
            v["vocab"] = json!(s.bpe.i2t);
            v
        }
        None => json!({
            "trained": false,
            "cfg": null,
            "vocab": [],
            "vocabSize": 0,
            "paramsCount": 0,
            "lastLoss": null,
        }),
    };
    status["training"] = json!(state.training.load(Ordering::SeqCst));
    status["paused"] = json!(state.control.pause.load(Ordering::SeqCst));
    status["history"] = json!(*lock(&state.history));
    status
}

#[tauri::command(async)]
fn save_file(
    app: AppHandle,
    filename: String,
    content: String,
    is_base64: bool,
) -> Result<String, String> {
    let bytes = if is_base64 {
        let b64 = content.split_once(',').map(|(_, b)| b).unwrap_or(&content);
        STANDARD
            .decode(b64)
            .map_err(|e| format!("Ошибка декодирования base64: {e}"))?
    } else {
        content.into_bytes()
    };

    let safe_name: String = filename
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let safe_name = if safe_name.is_empty() {
        "export.txt".to_string()
    } else {
        safe_name
    };

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() % 100_000)
        .unwrap_or(0);
    let stamped_name = match safe_name.rsplit_once('.') {
        Some((stem, ext)) => format!("{stem}_{ts}.{ext}"),
        None => format!("{safe_name}_{ts}"),
    };

    let mut dirs: Vec<PathBuf> = vec![
        PathBuf::from("/storage/emulated/0/Download"),
        PathBuf::from("/storage/emulated/0/Documents"),
    ];
    if let Ok(d) = app.path().download_dir() {
        dirs.push(d);
    }
    if let Ok(d) = app.path().app_data_dir() {
        dirs.push(d);
    }

    let mut last_err = String::from("Нет доступных папок для записи");
    for dir in dirs {
        let _ = std::fs::create_dir_all(&dir);
        for name in [&safe_name, &stamped_name] {
            let path = dir.join(name);
            match std::fs::write(&path, &bytes) {
                Ok(()) => return Ok(path.to_string_lossy().into_owned()),
                Err(e) => last_err = format!("{}: {e}", path.display()),
            }
        }
    }
    Err(format!("Не удалось сохранить файл ({last_err})"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            start_training,
            pause_training,
            stop_training,
            update_freeze,
            reset_model,
            generate_text,
            auto_config,
            eval_full,
            get_export_payload,
            save_model_json,
            load_model_json,
            load_model_file,
            read_text_file,
            get_model_status,
            save_file,
            check_gpu,
        ])
        .run(tauri::generate_context!())
        .expect("ошибка при запуске приложения Tauri");
}

