use russian_draughts_engine::{ENGINE_ID, ENGINE_NAME, ENGINE_PACKAGE, ENGINE_VERSION};

fn main() {
    println!("{ENGINE_NAME} v{ENGINE_VERSION}");
    println!("пакет   : {ENGINE_PACKAGE}");
    println!("ID          : {ENGINE_ID}");
    println!("архитектура: {}", std::env::consts::ARCH);
    println!("ОС      : {}", std::env::consts::OS);
}
