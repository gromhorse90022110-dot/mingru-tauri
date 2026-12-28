pub mod bpe;
pub mod model;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::model::{
    AutoConfig, EvalResult, ExportInfo, FreezeParams, GenParams, Generation, ModelState, Progress,
    QaPair, TrainControl, TrainData, TrainParams,
};

const NO_MODEL: &str = "Модель ещё не обучена и не загружена";
const BUSY: &str = "Идёт обучение — сначала остановите его";

#[derive(Default)]
pub struct AppState {
    pub model_state: Mutex<Option<ModelState>>,
    pub training: AtomicBool,
    pub control: Arc<TrainControl>,
    pub history: Mutex<Vec<Progress>>,
}

/// Блокировка, переживающая «отравление» мьютекса после паники в другом потоке.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Копия модели для фонового обучения: оригинал остаётся доступен для генерации и оценки.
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

fn run_training(app: AppHandle, data: TrainData, params: TrainParams, prev: Option<ModelState>) {
    let state = app.state::<AppState>();
    let control = Arc::clone(&state.control);

    // Паника внутри обучения не должна навсегда оставить флаг `training` взведённым.
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        model::train(&data, &params, prev.as_ref(), &control, |progress: Progress| {
            // Прогресс построения BPE нужен только для индикатора, не для графика.
            if progress.stage != "bpe" {
                lock(&state.history).push(progress.clone());
            }
            // Ошибка отправки события не должна прерывать обучение.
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

// Команды в корне крейта не должны быть `pub`: иначе `tauri::command`
// создаёт конфликтующие макросы и проект не компилируется.
// `command(async)` уводит тяжёлую работу и ожидание мьютексов с главного потока.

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

    let prev = lock(&state.model_state).as_ref().map(snapshot);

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
    // Разбор идёт без блокировки, чтобы не задерживать остальные команды.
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
    // Точки для восстановления графика после перезагрузки WebView.
    status["history"] = json!(*lock(&state.history));
    status
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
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
            get_model_status,
        ])
        .run(tauri::generate_context!())
        .expect("ошибка при запуске приложения Tauri");
}
