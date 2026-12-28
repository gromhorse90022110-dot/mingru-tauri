use rayon::prelude::*;

#[tauri::command]
fn check_rust_engine() -> String {
    let threads = rayon::current_num_threads();
    let sum: f32 = (0..200_000)
        .into_par_iter()
        .map(|i| (i as f32).sin().abs())
        .sum();
    format!(
        "Rust + Rayon активно!\nДоступно потоков CPU: {}\nКонтрольная сумма: {:.2}",
        threads, sum
    )
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![check_rust_engine])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
