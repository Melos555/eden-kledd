package app.plink.uke;

/** YIN pitch detection, sharpened by measuring across several periods. */
final class Pitch {
    static final float MIN_HZ = 75, MAX_HZ = 1100;
    private final int sr, maxLag, minLag;
    private final float[] d;

    Pitch(int sampleRate) {
        sr = sampleRate;
        maxLag = (int) (sr / MIN_HZ);
        minLag = (int) (sr / MAX_HZ);
        d = new float[maxLag + 2];
    }

    /** Frequency in Hz, or 0 when there is no clear note. */
    float detect(float[] b) {
        int w = b.length - maxLag - 2;
        float e = 0;
        for (float v : b) e += v * v;
        if (Math.sqrt(e / b.length) < 0.0012) return 0;

        for (int t = 1; t < d.length; t++) {
            float s = 0;
            for (int i = 0; i < w; i++) { float x = b[i] - b[i + t]; s += x * x; }
            d[t] = s;
        }
        float run = 0; int tau = -1;
        float prev = 1;
        for (int t = 1; t <= maxLag; t++) {
            run += d[t];
            float n = run > 0 ? d[t] * t / run : 1;
            if (t >= minLag && n < 0.15f) {
                if (tau < 0 || n < prev) tau = t; else break;
            } else if (tau > 0) break;
            prev = n;
        }
        if (tau < 0) return 0;
        double p = vertex(tau);
        for (int k = 2; k * p < maxLag - 3; k++) {
            int c = (int) Math.round(k * p), best = c;
            for (int t = c - 3; t <= c + 3; t++) if (d[t] < d[best]) best = t;
            if (Math.abs(best - c) == 3) break;
            p = vertex(best) / k;
        }
        return (float) (sr / p);
    }

    private double vertex(int t) {
        if (t < 2 || t >= d.length - 1) return t;
        double a = d[t - 1], b = d[t], c = d[t + 1], q = a - 2 * b + c;
        return q <= 0 ? t : t + 0.5 * (a - c) / q;
    }
}
