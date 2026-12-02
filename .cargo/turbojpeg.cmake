# Read by CMake through the CMAKE_TOOLCHAIN_FILE env var set in config.toml (optional
# `turbojpeg` feature only). Visual C++: link the C runtime DLL like the Rust code does.
set(WITH_CRT_DLL ON CACHE BOOL "" FORCE)
