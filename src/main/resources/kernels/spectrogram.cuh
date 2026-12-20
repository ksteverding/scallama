// Launch with 256 threads. The butterflies need at least N / 2.
// N = M times a power of two. The innermost transforms read every
// N / M-th sample. Bit reversal puts siblings next to each other so
// each subsequent stage can combine adjacent transforms in place.
template<int N, int M>
__device__ __forceinline__ void frame_fft(const double* weighed, const double* turn, double* work, double* energy, int kind) {
    static_assert(N <= 512 && N % M == 0 && N > M && ((N / M) & (N / M - 1)) == 0,
                  "256 threads, two buffers and a power of two subtransform count");
    double* real = work;
    double* imag = work + N;
    const int t = threadIdx.x;
    for (int f = t; f < N; f += blockDim.x) {
        const int seq = f / M, k = f % M;
        double a = 0, b = 0;
        if constexpr (M == 1) {
            a = weighed[seq];
        } else {
            for (int i = 0; i < M; i++) {
                const int j = 2 * (i * k % M) * (N / M);
                const double w = weighed[seq + i * (N / M)];
                a += w * turn[j];
                b += w * turn[j + 1];
            }
        }
        const int index = (__brev(seq) >> (__clz(N / M) + 1)) * M + k;
        real[index] = a;
        imag[index] = b;
    }
    __syncthreads();
    for (int len = M; len < N; len *= 2) {
        if (t < N / 2) {
            const int k = t % len;
            const int i = t + (t - k), j = i + len;
            const int angle = 2 * k * (N / (2 * len));
            const double c = turn[angle], s = turn[angle + 1];
            const double x = real[i], y = imag[i];
            const double a = c * real[j] - s * imag[j];
            const double b = s * real[j] + c * imag[j];
            real[i] = x + a;
            real[j] = x - a;
            imag[i] = y + b;
            imag[j] = y - b;
        }
        __syncthreads();
    }
    for (int k = t; k <= N / 2; k += blockDim.x) {
        const double power = real[k] * real[k] + imag[k] * imag[k];
        energy[k] = kind == 1 ? sqrt(power) : power;
    }
}

// Mel spectrogram (Backend.spectrogram), one block of 256 threads per frame.
// Power and magnitude agree for either sign of the sine term. Keep the direct
// transform for other frame sizes. A band takes the log10 of power (kind 0),
// the natural log of magnitude (1), or the natural log of power plus value (2).
extern "C" __global__ void spectrogram(const float* samples, const float* window, const float* filters, float* out, int hop,
                                       int size, int bands, int kind, float value) {
    constexpr int FRAME_MAX = 1024;
    __shared__ double turn[2 * FRAME_MAX];
    __shared__ double weighed[FRAME_MAX];
    __shared__ double energy[FRAME_MAX / 2 + 1];
    const int bins = size / 2 + 1;
    const float* frame = samples + (size_t)blockIdx.x * hop;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sincos(2.0 * 3.14159265358979323846 * i / size, &turn[2 * i + 1], &turn[2 * i]);
        weighed[i] = (double)frame[i] * (double)window[i];
    }
    __syncthreads();
    // The table of angles for either fast path takes only half
    // of turn. Use its spare half as the two transform buffers.
    if (size == 512) frame_fft<512, 1>(weighed, turn, turn + FRAME_MAX, energy, kind);
    else if (size == 400) frame_fft<400, 25>(weighed, turn, turn + FRAME_MAX, energy, kind);
    else for (int bin = threadIdx.x; bin < bins; bin += blockDim.x) {
        double real = 0.0, imaginary = 0.0;
        int at = 0;
        for (int i = 0; i < size; i++) {
            const double w = weighed[i];
            real += w * turn[2 * at];
            imaginary += w * turn[2 * at + 1];
            at += bin;
            if (at >= size) at -= size;
        }
        const double power = real * real + imaginary * imaginary;
        energy[bin] = kind == 1 ? sqrt(power) : power;
    }
    __syncthreads();
    for (int band = threadIdx.x; band < bands; band += blockDim.x) {
        double sum = 0.0;
        for (int bin = 0; bin < bins; bin++) sum += energy[bin] * (double)filters[(size_t)band * bins + bin];
        const double clamped = sum == sum ? fmax(sum, (double)value) : sum;
        const double heard = kind == 0 ? log10(clamped) : kind == 1 ? log(clamped) : log(sum + (double)value);
        out[(size_t)blockIdx.x * bands + band] = (float)heard;
    }
}
