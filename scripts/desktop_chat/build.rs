fn main() {
    println!("cargo:rerun-if-changed=ui");
    // Windows can use the original 128x128 PNG unchanged inside an ICO directory.
    let png = include_bytes!("../../images/webui_logo.png");
    let mut ico = vec![0, 0, 1, 0, 1, 0, 128, 128, 0, 0, 1, 0, 24, 0];
    ico.extend((png.len() as u32).to_le_bytes());
    ico.extend(22u32.to_le_bytes());
    ico.extend(png);
    std::fs::create_dir_all("gen/ui").unwrap();
    // Inline the supplied SVG so the WebView can pause its SMIL timeline.
    let page = include_str!("ui/index.html").replace("<!-- halo -->", include_str!("ui/halo.svg"));
    std::fs::write("gen/ui/index.html", page).unwrap();
    for asset in ["chat.css", "chat.js", "icons.js"] {
        std::fs::copy(format!("ui/{asset}"), format!("gen/ui/{asset}")).unwrap();
    }
    std::fs::write("gen/ui/webui_logo.png", png).unwrap();
    std::fs::write("gen/instinct.ico", ico).unwrap();
    tauri_build::build()
}
