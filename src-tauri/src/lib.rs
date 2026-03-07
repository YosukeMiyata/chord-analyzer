use std::sync::Mutex;

struct PythonBackendState {
    port: Mutex<u16>,
}

#[tauri::command]
fn get_backend_url(state: tauri::State<PythonBackendState>) -> String {
    let port = state.port.lock().unwrap();
    format!("http://127.0.0.1:{}", *port)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_http::init())
        .manage(PythonBackendState {
            port: Mutex::new(18234),
        })
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
