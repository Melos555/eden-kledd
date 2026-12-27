package app.plink.uke;

import java.util.Arrays;

/** Turns raw pitch readings into "which string, how far off, is it tuned". */
final class Tracker {
    static final float IN = 4, OUT = 6;
    Tuning tuning = Tuning.ALL[0];
    double a4 = 440;
    int lock = -1;
    boolean active, inTune, justTuned;
    int string = -1, midi = -1;
    float cents;
    final boolean[] tuned = new boolean[4];

    private final float[] hist = new float[5];
    private int count;
    private long lastHeard, inSince = -1, offSince = -1;

    void reset() { active = inTune = justTuned = false; string = midi = -1; count = 0; inSince = offSince = -1; }
    void clearTuned() { Arrays.fill(tuned, false); }
    boolean allTuned() { for (boolean b : tuned) if (!b) return false; return tuning.midi.length > 0; }

    void feed(float hz, long now) {
        justTuned = false;
        if (hz <= 0) {
            if (now - lastHeard > 250) { count = 0; inSince = offSince = -1; }
            if (active && now - lastHeard > 2000) reset();
            return;
        }
        if (count > 0 && Math.abs(centsBetween(hz, median())) > 80) count = 0;
        hist[count++ % 5] = hz;
        if (count >= 1000) count = 500;
        if (count < 3) return;

        float f = median();
        int s = -1, m;
        if (tuning.midi.length == 0) {
            m = (int) Math.round(69 + 12 * Math.log(f / a4) / Math.log(2));
        } else {
            s = lock;
            if (s < 0) {
                double best = 600;
                for (int i = 0; i < tuning.midi.length; i++) {
                    double c = Math.abs(centsBetween(f, Tuning.hz(tuning.midi[i], a4)));
                    if (c < best) { best = c; s = i; }
                }
                if (s < 0) return;
            }
            m = tuning.midi[s];
        }
        lastHeard = now;
        float c = (float) centsBetween(f, Tuning.hz(m, a4));
        boolean same = active && m == midi && s == string && Math.abs(c - cents) < 60;
        cents = same ? cents + (c - cents) * 0.35f : c;
        if (!same) { inTune = false; inSince = offSince = -1; }
        active = true; midi = m; string = s;

        inTune = Math.abs(cents) <= (inTune ? OUT : IN);
        if (inTune) {
            offSince = -1;
            if (inSince < 0) inSince = now;
            if (now - inSince >= 350 && s >= 0 && !tuned[s]) { tuned[s] = true; justTuned = true; }
        } else {
            inSince = -1;
            if (offSince < 0) offSince = now;
            if (s >= 0 && Math.abs(cents) > 10 && now - offSince > 350) tuned[s] = false;
        }
    }

    private float median() {
        int n = Math.min(count, 5);
        float[] a = Arrays.copyOf(hist, n);
        Arrays.sort(a);
        return a[n / 2];
    }
    static double centsBetween(double f, double ref) { return 1200 * Math.log(f / ref) / Math.log(2); }
}
