use rayon::prelude::*;

#[tauri::command]
fn test_engine(text: Option<String>) -> String {
    let threads = rayon::current_num_threads();
    let sum: f32 = (0..200_000)
        .into_par_iter()
        .map(|i| (i as f32).sin().abs())
        .sum();
    let input_info = match text {
        Some(t) if !t.trim().is_empty() => format!("\nПолучен текст: «{}»", t),
        _ => String::new(),
    };
    format!(
        "Rust + Rayon активно!\nДоступно потоков CPU: {}\nКонтрольная сумма: {:.2}{}",
        threads, sum, input_info
    )
}

#[tauri::command]
fn check_rust_engine() -> String {
    test_engine(None)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![test_engine, check_rust_engine])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
