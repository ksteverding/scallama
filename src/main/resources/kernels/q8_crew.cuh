// Products of Q8_0 weights with the rows of a batch, in blocks whose warps have jobs of their own.
//
// The tiles of tensor.cu bring 64 columns of a weight row at a time, 68 bytes, and every warp asks for them, unpacks
// them and multiplies in turn. The card's memory gives half a line of 128 bytes no faster than a whole one, so weights
// came at half its speed, and with few blocks each step waited for the one before. Here `openers` bring 128 or 256
// columns of a row at once and unpack them, `bringers` bring the inputs, and all other warps multiply. A block is as
// tall as `Q8TileShapes` makes it: one to a multiprocessor for a short batch, which reads each weight once.
//
// The sums are those of the tiles to the bit: block by block in the order of the columns, one rounding for the scale of
// the weights and one for the sum. For cols % 64 == 0.
extern __shared__ __align__(16) u8 crew_memory[];

// Where things lie in the shared memory of a block: weights as they are stored in two places, a part of 128 or 256
// columns in each; unpacked weights in two, 64 columns in each with their scales behind them; inputs of 64 columns
// with their scales in `ahead` places.
struct CrewPlaces {
    int pieces;      // of 16 bytes that a part of a row lies in
    unsigned stored, stored_size, ready, ready_size, inputs, input_size, input_scales;
    __device__ __forceinline__ CrewPlaces(const u8* w, int groups, int tall, int eights, int part) {
        // The rows begin 4, 8 or 12 bytes into a piece where a row is no multiple of 16 bytes: a part then touches one more.
        pieces = (part * 68 + 15) / 16 + (((groups / 2) & 3) != 0 || ((size_t)w & 15) != 0);
        stored = (unsigned)__cvta_generic_to_shared(crew_memory); stored_size = tall * pieces * 16;
        ready = stored + 2 * stored_size;                         ready_size = tall * 72;
        inputs = ready + 2 * ready_size;                          input_size = eights * 8 * 72;
        input_scales = eights * 8 * 64;
    }
};

__device__ __forceinline__ void crew_wait(int pending) {
    if (pending == 0) asm volatile("cp.async.wait_group 0;");
    else asm volatile("cp.async.wait_group 1;");
}

// Bring the weights of rows r0 to r0 + tall and unpack them. A thread waits for its own copies only, so what is asked
// for in one step is waited for in a step before the one that unpacks it, and the barrier between tells all openers.
__device__ __forceinline__ void crew_open(const u8* __restrict__ w, int rows, int groups, int r0, int tall, int doublings,
                                          const CrewPlaces& at, int tid, int crew) {
    const int steps = groups / 2, part = 1 << doublings, row_bytes = groups * 34;
    const int down = crew / at.pieces, over = crew % at.pieces, r1 = tid / at.pieces, c1 = tid % at.pieces;
    auto ask = [&](int k) {
        const int first = k * part;
        if (first < steps) {
            const unsigned to = at.stored + (k & 1) * at.stored_size;
            #pragma unroll 1
            for (int r = r1, c = c1; r < tall;) {
                const size_t from = (size_t)w + (size_t)min(r0 + r, rows - 1) * row_bytes + first * 68;
                async_cg_16(to + (r * at.pieces + c) * 16, reinterpret_cast<const void*>((from & ~(size_t)15) + c * 16),
                            c * 16 < (int)(from & 15) + (steps - first) * 68);
                r += down; c += over;
                if (c >= at.pieces) { c -= at.pieces; ++r; }
            }
        }
        asm volatile("cp.async.commit_group;");
    };
    // A thread takes a block of 32 weights: 34 bytes that begin at a word or in the middle of one, out of three pieces.
    auto unpack = [&](int step) {
        const int k = step >> doublings, within = 17 * (step - k * part);
        const unsigned from = at.stored + (k & 1) * at.stored_size, to = at.ready + (step & 1) * at.ready_size;
        #pragma unroll 1
        for (int i = tid; i < tall * 2; i += crew) {
            const int r = i >> 1, half = i & 1;
            const int word = (int)((((size_t)w + (size_t)min(r0 + r, rows - 1) * row_bytes + k * part * 68) & 15) >> 2) + within + 8 * half;
            const unsigned p = from + (r * at.pieces + (word >> 2)) * 16;
            unsigned v[12];
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[4 * j]), "=r"(v[4 * j + 1]), "=r"(v[4 * j + 2]), "=r"(v[4 * j + 3]) : "r"(p + j * 16));
            #pragma unroll
            for (int j = 0; j < 10; ++j) v[j] = word & 2 ? v[j + 2] : v[j];
            #pragma unroll
            for (int j = 0; j < 9; ++j) v[j] = word & 1 ? v[j + 1] : v[j];
            const unsigned sh = half ? 32 : 16;
            #pragma unroll
            for (int c = 0; c < 2; ++c)
                asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(to + async_swz64(r, 2 * half + c)),
                             "r"(__funnelshift_rc(v[4 * c], v[4 * c + 1], sh)), "r"(__funnelshift_rc(v[4 * c + 1], v[4 * c + 2], sh)),
                             "r"(__funnelshift_rc(v[4 * c + 2], v[4 * c + 3], sh)), "r"(__funnelshift_rc(v[4 * c + 3], v[4 * c + 4], sh)));
            // The scales of rows g and g + 8 lie together, first for one half of the columns, then for the other.
            const float scale = __half2float(__ushort_as_half((unsigned short)(half ? v[0] >> 16 : v[0])));
            asm volatile("st.shared.f32 [%0], %1;" :: "r"(to + tall * 64 + ((r >> 4) * 8 + (r & 7)) * 16 + (2 * half + ((r >> 3) & 1)) * 4), "f"(scale));
        }
    };
    ask(0);
    ask(1);
    crew_wait(1);
    __syncthreads();
    unpack(0);
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int last = part - 1 - (step & (part - 1));      // steps to the last of this part
        if (last == 0) ask((step >> doublings) + 2);          // it was unpacked a step ago: its place is free
        if (step + 1 < steps) unpack(step + 1);
        if (last == 1) crew_wait(0);                          // the next step begins to unpack the next part
        __syncthreads();
    }
}

// Bring the inputs t0 to t0 + n, `ahead` - 1 steps before they are multiplied.
__device__ __forceinline__ void crew_bring(const s8* __restrict__ xq, const float* __restrict__ xd, int cols, int t0, int n, int ahead,
                                           const CrewPlaces& at, int tid, int crew) {
    const int groups = cols / 32, steps = groups / 2;
    // Threads a crew apart take rows a multiple of 8 apart, whose pieces lie alike.
    const s8* const values = xq + (size_t)(t0 + (tid >> 2)) * cols + (tid & 3) * 16;
    const float* const scales = xd + (size_t)(t0 + tid) * groups;
    const unsigned value_to = at.inputs + async_swz64(tid >> 2, tid & 3), scale_to = at.inputs + at.input_scales + tid * 8;
    unsigned slot = 0;
    auto ask = [&](int step) {
        if (step < steps) {
            #pragma unroll 1
            for (int i = tid, j = 0; i < n * 4; i += crew, j += crew >> 2)
                async_cg_16(value_to + slot + j * 64, values + (size_t)j * cols + step * 64, true);
            #pragma unroll 1
            for (int j = tid; j < n; j += crew) async_ca_8(scale_to + slot + (j - tid) * 8, scales + (size_t)(j - tid) * groups + step * 2, true);
        }
        slot = slot + at.input_size == ahead * at.input_size ? 0 : slot + at.input_size;
        asm volatile("cp.async.commit_group;");
    };
    #pragma unroll 1
    for (int step = 0; step + 1 < ahead; ++step) ask(step);
    crew_wait(ahead - 2);
    __syncthreads();
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        ask(step + ahead - 1);
        crew_wait(ahead - 2);
        __syncthreads();
    }
}

// Multiply MH tiles of 16 weight rows by at most NQ of 8 input rows a warp. HALVES takes the two blocks of 32 columns of
// a step one after the other, with fewer registers for more warps; otherwise both are loaded at once, for fewer loads.
template <int MH, int NQ, bool HALVES>
__device__ __forceinline__ void crew_multiply(float* __restrict__ y, int rows, int n, int steps, int r0, int t0, int nt, int tall, int wide,
                                              int ahead, int eights, const CrewPlaces& at) {
    constexpr float SHIFT = 12582912.0f; // 1.5 * 2^23: an integer added to its bits is added to its value
    constexpr int ROUNDS = HALVES ? 2 : 1, HELD = HALVES ? 1 : 2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int most = (eights + wide - 1) / wide, h0 = warp / wide * MH, q0 = warp % wide * most, nq = min(most, (nt + 7) / 8 - q0);
    float acc[MH][NQ][4];
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[h][q][i] = 0.0f;
    // Kept in registers: as constants they are moved into place before every product.
    int from[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) asm volatile("mov.u32 %0, 0x4B400000;" : "=r"(from[i]));
    const unsigned a_at = async_swz64(16 * h0 + (lane & 15), lane >> 4), as_at = tall * 64 + (h0 * 8 + g) * 16;
    const unsigned b_at = async_swz64(8 * q0 + (lane & 7), HALVES ? (lane >> 3) & 1 : lane >> 3), bs_at = at.input_scales + (8 * q0 + 2 * t) * 8;
    unsigned slot = 0;
    __syncthreads();
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const unsigned aa = at.ready + (step & 1) * at.ready_size, bb = at.inputs + slot;
        slot = slot + at.input_size == ahead * at.input_size ? 0 : slot + at.input_size;
        #pragma unroll
        for (int round = 0; round < ROUNDS; ++round) {
            int a[MH][HELD][4];
            float ra[MH][2 * HELD], rs[MH][2 * HELD];
            #pragma unroll
            for (int h = 0; h < MH; ++h) {
                #pragma unroll
                for (int s = 0; s < HELD; ++s)
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(a[h][s][0]), "=r"(a[h][s][1]), "=r"(a[h][s][2]), "=r"(a[h][s][3]) : "r"(aa + (a_at ^ ((round + s) * 32)) + h * 1024));
                const unsigned p = aa + as_at + h * 128 + round * 8;
                if constexpr (HALVES) asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(ra[h][0]), "=f"(ra[h][1]) : "r"(p));
                else asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(ra[h][0]), "=f"(ra[h][1]), "=f"(ra[h][2]), "=f"(ra[h][3]) : "r"(p));
                #pragma unroll
                for (int i = 0; i < 2 * HELD; ++i) rs[h][i] = -ra[h][i] * SHIFT;
            }
            #pragma unroll
            for (int q = 0; q < NQ; ++q)
                if (q < nq) {
                    int b[2 * HELD];
                    float xv[2][HELD]; // of input rows 2t and 2t + 1
                    const unsigned p = bb + (b_at ^ (round * 32)) + q * 512, ps = bb + bs_at + q * 64;
                    if constexpr (HALVES) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b[0]), "=r"(b[1]) : "r"(p));
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) asm volatile("ld.shared.f32 %0, [%1];" : "=f"(xv[i][0]) : "r"(ps + i * 8 + round * 4));
                    } else {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(p));
                        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(xv[0][0]), "=f"(xv[0][1]), "=f"(xv[1][0]), "=f"(xv[1][1]) : "r"(ps));
                    }
                    #pragma unroll
                    for (int h = 0; h < MH; ++h)
                        #pragma unroll
                        for (int s = 0; s < HELD; ++s) {
                            int c[4];
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                                         : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                                         : "r"(a[h][s][0]), "r"(a[h][s][1]), "r"(a[h][s][2]), "r"(a[h][s][3]), "r"(b[2 * s]), "r"(b[2 * s + 1]),
                                           "r"(from[0]), "r"(from[1]), "r"(from[2]), "r"(from[3]));
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                acc[h][q][i] = fmaf(fmaf(ra[h][2 * s + (i >> 1)], __int_as_float(c[i]), rs[h][2 * s + (i >> 1)]), xv[i & 1][s], acc[h][q][i]);
                        }
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < MH; ++h)
        #pragma unroll
        for (int q = 0; q < NQ; ++q)
            if (q < nq)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r0 + 16 * (h0 + h) + g + 8 * (i >> 1), x = 8 * (q0 + q) + 2 * t + (i & 1);
                    if (r < rows && x < nt) y[(size_t)(t0 + x) * rows + r] = acc[h][q][i];
                }
}

// tall: weight rows of a block; wide: warps side by side along the inputs; ahead: 2 or 3; doublings: 1 for 128 columns
// of weights at once, 2 for 256.
template <int MH, int NQ, bool HALVES>
__device__ __forceinline__ void q8_crew(const u8* __restrict__ w, const s8* __restrict__ xq, const float* __restrict__ xd, float* __restrict__ y,
                                        int rows, int cols, int n, int tall, int wide, int ahead, int bringers, int openers, int doublings) {
    const int groups = cols / 32, warp = threadIdx.x >> 5, multipliers = (blockDim.x >> 5) - bringers - openers;
    const int eights = ((n + 7) / 8 + (int)gridDim.y - 1) / (int)gridDim.y, t0 = 8 * eights * blockIdx.y, nt = min(8 * eights, n - t0);
    const int r0 = blockIdx.x * tall;
    if (nt <= 0) return;
    const CrewPlaces at(w, groups, tall, eights, 1 << doublings);
    if (warp < multipliers) crew_multiply<MH, NQ, HALVES>(y, rows, n, groups / 2, r0, t0, nt, tall, wide, ahead, eights, at);
    else if (warp < multipliers + bringers) crew_bring(xq, xd, cols, t0, nt, ahead, at, threadIdx.x - multipliers * 32, bringers * 32);
    else crew_open(w, rows, groups, r0, tall, doublings, at, threadIdx.x - (multipliers + bringers) * 32, openers * 32);
}

#define CREW_ENTRY(MH, NQ, HALVES, MOST)                                                                                        \
    extern "C" __global__ __launch_bounds__(MOST)                                                                               \
    void crew_q8_0_##MH##x##NQ(const u8* w, const s8* xq, const float* xd, float* y, int rows, int cols, int n,                 \
                               int tall, int wide, int ahead, int bringers, int openers, int doublings) {                       \
        q8_crew<MH, NQ, HALVES>(w, xq, xd, y, rows, cols, n, tall, wide, ahead, bringers, openers, doublings);                  \
    }

// The most threads a block may have with the registers these take: 65,536 for all of them.
CREW_ENTRY(1, 4, false, 704)
CREW_ENTRY(2, 4, false, 512)
CREW_ENTRY(3, 4, true, 640)
