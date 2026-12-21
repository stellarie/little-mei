//! Direct `extern "C"` FFI bindings to `little_gemm` (`little_gemm.dll`).

#[link(name = "little_gemm")]
extern "C" {
    pub fn little_abi_version() -> i32;
    pub fn little_max_threads() -> i32;

    pub fn little_act_kp(k: i64) -> i64;
    pub fn little_act_quantize(
        x: *const f32,
        m: i64,
        k: i64,
        xq: *mut i8,
        xs: *mut f32,
        bsum: *mut i32,
        threads: i32,
    );

    pub fn little_q8_kp(k: i64) -> i64;
    pub fn little_q8_quantize(
        w: *const f32,
        n: i64,
        k: i64,
        pow2_scale: i32,
        wq: *mut i8,
        ws: *mut u16,
    );
    pub fn little_q8_gemm(
        x: *const f32,
        m: i64,
        wq: *const i8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    pub fn little_q8_gemv(
        x: *const f32,
        wq: *const i8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    pub fn little_q8_gemm_q(
        xq: *const i8,
        xs: *const f32,
        m: i64,
        wq: *const i8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;

    pub fn little_t2_kp(k: i64) -> i64;
    pub fn little_t2_quantize(w: *const f32, n: i64, k: i64, tern: *mut i8, ws: *mut u16);
    pub fn little_t2_pack(tern: *const i8, n: i64, k: i64, packed: *mut u8);
    pub fn little_t2_gemm(
        x: *const f32,
        m: i64,
        wp: *const u8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    pub fn little_t2_gemv(
        x: *const f32,
        wp: *const u8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
    pub fn little_t2_gemm_q(
        xq: *const i8,
        xs: *const f32,
        bsum: *const i32,
        m: i64,
        wp: *const u8,
        ws: *const u16,
        n: i64,
        k: i64,
        y: *mut f32,
        threads: i32,
    ) -> i32;
}
