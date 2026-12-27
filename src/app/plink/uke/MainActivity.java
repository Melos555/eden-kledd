package app.plink.uke;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.graphics.drawable.*;
import android.media.*;
import android.net.Uri;
import android.os.*;
import android.provider.Settings;
import android.view.*;
import android.widget.*;

public class MainActivity extends Activity {
    static final int SR = 44100, FRAME = 4096, HOP = 1024;
    final Tracker tracker = new Tracker();
    TunerView view;
    private Button tuningBtn, hearBtn, a4Btn;
    private TextView help;
    private SharedPreferences prefs;
    private volatile Thread mic;
    private volatile long muteUntil;
    private AudioTrack tone;
    private boolean asked;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        asked = b != null && b.getBoolean("asked");
        prefs = getSharedPreferences("plink", MODE_PRIVATE);
        int ti = prefs.getInt("tuning", 0);
        tracker.tuning = Tuning.ALL[ti >= 0 && ti < Tuning.ALL.length ? ti : 0];
        tracker.a4 = prefs.getInt("a4", 440);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        Typeface font = getResources().getFont(R.font.baloo);
        int pad = dp(16);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(getColor(R.color.bg));
        root.setOnApplyWindowInsetsListener((v, in) -> {
            v.setPadding(in.getSystemWindowInsetLeft(), in.getSystemWindowInsetTop(), in.getSystemWindowInsetRight(), in.getSystemWindowInsetBottom());
            return in;
        });

        tuningBtn = button(font);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, dp(48));
        lp.gravity = Gravity.CENTER_HORIZONTAL; lp.setMargins(pad, dp(12), pad, dp(8));
        root.addView(tuningBtn, lp);

        view = new TunerView(this, tracker, font);
        root.addView(view, new LinearLayout.LayoutParams(-1, 0, 1));

        LinearLayout foot = new LinearLayout(this);
        foot.setOrientation(LinearLayout.VERTICAL);
        foot.setPadding(pad, dp(12), pad, dp(16));
        help = new TextView(this);
        help.setTypeface(font); help.setTextSize(16); help.setTextColor(getColor(R.color.ink));
        help.setGravity(Gravity.CENTER); help.setMinLines(2);
        foot.addView(help, new LinearLayout.LayoutParams(-1, -2));
        LinearLayout row = new LinearLayout(this);
        hearBtn = button(font); a4Btn = button(font);
        LinearLayout.LayoutParams a = new LinearLayout.LayoutParams(0, dp(52), 1), z = new LinearLayout.LayoutParams(0, dp(52), 1);
        a.setMargins(0, dp(8), dp(6), 0); z.setMargins(dp(6), dp(8), 0, 0);
        row.addView(hearBtn, a); row.addView(a4Btn, z);
        foot.addView(row);
        root.addView(foot);
        setContentView(root);

        view.onPeg = i -> { tracker.lock = tracker.lock == i ? -1 : i; tracker.reset(); refresh(); };
        tuningBtn.setOnClickListener(v -> pickTuning());
        a4Btn.setOnClickListener(v -> pickA4());
        hearBtn.setOnClickListener(v -> {
            if (!hasMic()) askMic();
            else if (tracker.lock >= 0) play(Tuning.hz(tracker.tuning.midi[tracker.lock], tracker.a4));
        });
        refresh();
    }

    private int dp(float v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    private Button button(Typeface f) {
        Button b = new Button(this);
        b.setTypeface(f); b.setTextSize(17); b.setAllCaps(false); b.setTextColor(getColor(R.color.ink));
        b.setStateListAnimator(null); b.setSingleLine(true); b.setPadding(dp(20), 0, dp(20), 0);
        GradientDrawable g = new GradientDrawable();
        g.setColor(getColor(R.color.chip)); g.setCornerRadius(dp(26));
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x33D92B6A), g, null));
        return b;
    }

    private void refresh() {
        boolean ok = hasMic(), locked = tracker.lock >= 0, any = tracker.tuning.midi.length == 0;
        tuningBtn.setText(tracker.tuning.name + "  ▾");
        a4Btn.setText("A = " + Math.round(tracker.a4) + " Hz");
        view.idle = ok ? (any ? "Play a note" : "Pluck a string") : "I need the mic to hear you";
        String n = locked ? Tuning.note(tracker.tuning.midi[tracker.lock]) : "";
        hearBtn.setText(!ok ? "Allow mic" : locked ? "Hear " + n : "Hear note");
        boolean on = !ok || locked;
        hearBtn.setEnabled(on); hearBtn.setAlpha(on ? 1 : 0.55f);
        help.setText(!ok ? "Sound is only measured, never saved or sent."
            : any ? "Listening for any note at all."
            : locked ? "Locked on " + n + ". Tap its peg again to go back to auto."
            : "Auto: I’ll work out which string it is. Tap a peg to lock one.");
        view.invalidate();
    }

    private void pickTuning() {
        String[] names = new String[Tuning.ALL.length]; int cur = 0;
        for (int i = 0; i < names.length; i++) { names[i] = Tuning.ALL[i].name; if (Tuning.ALL[i] == tracker.tuning) cur = i; }
        new AlertDialog.Builder(this).setTitle("Tuning").setSingleChoiceItems(names, cur, (d, i) -> {
            tracker.tuning = Tuning.ALL[i]; tracker.lock = -1; tracker.reset(); tracker.clearTuned();
            prefs.edit().putInt("tuning", i).apply(); d.dismiss(); refresh();
        }).setNegativeButton("Cancel", null).show();
    }

    private void pickA4() {
        NumberPicker np = new NumberPicker(this);
        np.setMinValue(415); np.setMaxValue(466); np.setValue((int) Math.round(tracker.a4)); np.setWrapSelectorWheel(false);
        new AlertDialog.Builder(this).setTitle("Reference pitch for A").setView(np)
            .setPositiveButton("Set", (d, w) -> { np.clearFocus(); setA4(np.getValue()); })
            .setNeutralButton("Reset to 440", (d, w) -> setA4(440)).setNegativeButton("Cancel", null).show();
    }
    private void setA4(int v) { tracker.a4 = v; tracker.reset(); tracker.clearTuned(); prefs.edit().putInt("a4", v).apply(); refresh(); }

    // ---- microphone ----
    private boolean hasMic() { return checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED; }
    private void askMic() {
        if (asked && !shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO))
            startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", getPackageName(), null)));
        else { asked = true; requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1); }
    }
    @Override public void onRequestPermissionsResult(int c, String[] p, int[] r) { refresh(); if (hasMic()) listen(); }
    @Override protected void onSaveInstanceState(Bundle b) { super.onSaveInstanceState(b); b.putBoolean("asked", asked); }
    @Override protected void onResume() {
        super.onResume(); refresh();
        if (hasMic()) listen(); else if (!asked) askMic();
    }
    @Override protected void onPause() { super.onPause(); mic = null; stopTone(); tracker.reset(); }

    private void listen() {
        if (mic != null) return;
        Thread th = new Thread(this::loop, "mic");
        mic = th; th.start();
    }

    private AudioRecord open() {
        int min = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        boolean raw = "true".equals(((AudioManager) getSystemService(AUDIO_SERVICE)).getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED));
        int[] src = raw ? new int[]{MediaRecorder.AudioSource.UNPROCESSED, MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.MIC}
                        : new int[]{MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.MIC};
        for (int s : src) {
            AudioRecord r = null;
            try {
                r = new AudioRecord(s, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min, FRAME * 4));
                if (r.getState() == AudioRecord.STATE_INITIALIZED) {
                    r.startRecording();
                    if (r.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) return r;
                }
            } catch (RuntimeException ignored) { }
            if (r != null) r.release();
        }
        return null;
    }

    private void loop() {
        Thread me = Thread.currentThread();
        AudioRecord rec = open();
        if (rec == null) {
            runOnUiThread(() -> { if (mic == me) { mic = null; help.setText("Another app is using the mic. Close it, then come back here."); } });
            return;
        }
        Pitch pitch = new Pitch(SR);
        short[] in = new short[HOP]; float[] buf = new float[FRAME];
        float lx = 0, ly = 0;
        try {
            while (mic == me) {
                int got = 0;
                while (got < HOP) { int n = rec.read(in, got, HOP - got); if (n <= 0) return; got += n; }
                System.arraycopy(buf, HOP, buf, 0, FRAME - HOP);
                float e = 0;
                for (int i = 0; i < HOP; i++) {   // drop rumble below about 50 Hz
                    float x = in[i] / 32768f; ly = 0.993f * (ly + x - lx); lx = x;
                    buf[FRAME - HOP + i] = ly; e += ly * ly;
                }
                float lvl = (float) Math.sqrt(e / HOP);
                long now = SystemClock.elapsedRealtime();
                float hz = now < muteUntil ? 0 : pitch.detect(buf);
                runOnUiThread(() -> { if (mic == me) heard(hz, lvl, now); });
            }
        } finally {
            try { rec.stop(); } catch (IllegalStateException ignored) { }
            rec.release();
            runOnUiThread(() -> { if (mic == me) { mic = null; help.setText("The mic cut out. Leave the app and come back to restart it."); } });
        }
    }

    void heard(float hz, float lvl, long now) {
        boolean was = tracker.active;
        tracker.feed(hz, now); view.level = lvl;
        if (tracker.justTuned) view.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS);
        if (tracker.active || was) view.invalidate();
    }

    // ---- reference note ----
    static short[] pluck(double hz) {
        short[] s = new short[SR * 2];
        double[] amp = {1, 0.45, 0.22, 0.1, 0.05};
        for (int i = 0; i < s.length; i++) {
            double t = i / (double) SR, v = 0;
            for (int k = 0; k < amp.length; k++) v += amp[k] * Math.exp(-t * (1.6 + 1.3 * k)) * Math.sin(2 * Math.PI * hz * (k + 1) * t);
            s[i] = (short) (v * 14000 * Math.min(1, t / 0.004) * Math.min(1, (2 - t) / 0.05));
        }
        return s;
    }
    private void stopTone() { if (tone != null) { tone.release(); tone = null; } muteUntil = 0; }
    private void play(double hz) {
        stopTone();
        short[] s = pluck(hz);
        tone = new AudioTrack.Builder()
            .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build())
            .setAudioFormat(new AudioFormat.Builder().setSampleRate(SR).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
            .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(s.length * 2).build();
        tone.write(s, 0, s.length);
        muteUntil = SystemClock.elapsedRealtime() + 2300;   // don't tune to ourselves
        tracker.reset(); view.invalidate();
        tone.play();
    }
}
