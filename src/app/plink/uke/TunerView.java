package app.plink.uke;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.*;
import android.view.MotionEvent;
import android.view.View;

/** A ukulele head whose bow slides along the rail and lands on it when the string is in tune. */
final class TunerView extends View {
    interface OnPeg { void tap(int string); }

    final Tracker t;
    OnPeg onPeg;
    String idle = "Pluck a string";
    float level;
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();
    private final Typeface font;
    private final float dp;
    private final int bg, ink, chip, good, rail;
    private float bow = -1, joy, wobble;
    private final float[] px = new float[4], py = new float[4];

    TunerView(Context c, Tracker t, Typeface font) {
        super(c);
        this.t = t; this.font = font;
        dp = getResources().getDisplayMetrics().density;
        bg = c.getColor(R.color.bg); ink = c.getColor(R.color.ink); chip = c.getColor(R.color.chip);
        good = c.getColor(R.color.good); rail = c.getColor(R.color.rail);
    }

    void settle() { step(1); invalidate(); }

    private boolean step(float k) {
        float to = t.active ? Math.max(-1, Math.min(1, t.cents / 50)) : -1;
        if (t.active && t.inTune) to = 0;
        float j = t.active && t.inTune ? 1 : 0;
        bow += (to - bow) * k; joy += (j - joy) * k;
        return Math.abs(to - bow) > 0.002f || Math.abs(j - joy) > 0.01f || t.active;
    }

    private void fill(int color) { p.setShader(null); p.setStyle(Paint.Style.FILL); p.setColor(color); }
    private void line(int color, float w) {
        p.setShader(null); p.setStyle(Paint.Style.STROKE); p.setStrokeCap(Paint.Cap.ROUND); p.setStrokeWidth(w); p.setColor(color);
    }
    private void text(Canvas c, String s, float x, float y, float size, int color) {
        fill(color); p.setTypeface(font); p.setTextAlign(Paint.Align.CENTER); p.setTextSize(size);
        float max = getWidth() - 32 * dp, w = p.measureText(s);
        if (w > max) p.setTextSize(size * max / w);
        c.drawText(s, x, y, p);
    }

    @Override protected void onDraw(Canvas c) {
        boolean motion = ValueAnimator.areAnimatorsEnabled();
        boolean more = step(motion ? 0.2f : 1);
        wobble += 0.9f;
        float W = getWidth(), H = getHeight(), cx = W / 2;

        // Words: the note, then what to do about it
        float noteSize = Math.min(H * 0.2f, 130 * dp);
        float noteY = noteSize * 0.86f, hintY = noteY + 34 * dp;
        if (t.active) {
            text(c, Tuning.note(t.midi), cx, noteY, noteSize, t.inTune ? good : ink);
            int n = Math.round(Math.abs(t.cents));
            String verb = t.cents < 0 ? "Tighten" : "Loosen", side = t.cents < 0 ? " flat" : " sharp";
            String h = t.inTune ? (t.allTuned() ? "All four in tune. Go play!" : "In tune!")
                : n >= 100 ? verb + ", " + (t.cents < 0 ? "way flat" : "way sharp")
                : verb + ", " + n + (n == 1 ? " cent" : " cents") + side;
            text(c, h, cx, hintY, 24 * dp, t.inTune ? good : ink);
        } else {
            text(c, idle, cx, noteY * 0.8f, 36 * dp, ink);
            text(c, "The bow lands on my head when you’re in tune", cx, noteY * 0.8f + 32 * dp, 17 * dp, ink);
        }

        // Rail
        float railY = hintY + 46 * dp, half = W / 2 - 38 * dp;
        line(rail, 3 * dp);
        c.drawLine(cx - half, railY, cx + half, railY, p);
        for (int i = -5; i <= 5; i++) {
            if (i == 0) continue;
            float x = cx + half * i / 5, l = (i == -5 || i == 5 ? 10 : 6) * dp;
            c.drawLine(x, railY - l, x, railY + l, p);
        }

        // Head geometry
        float top = railY + 12 * dp, nut = H - Math.max(46 * dp, H * 0.08f), hh = nut - top;
        float hw = Math.min(W * 0.46f, hh * 0.72f), l = cx - hw / 2, r = cx + hw / 2, nw = hw * 0.27f;
        float s = hw / 100;

        // Pegs behind the head
        float up = top + hh * 0.52f, lo = top + hh * 0.78f, R = Math.min(30 * dp, hh * 0.115f);
        float off = hw / 2 + R + 22 * dp;
        off = Math.min(off, W / 2 - R - 8 * dp);
        px[0] = cx - off; py[0] = lo; px[1] = cx - off; py[1] = up;
        px[2] = cx + off; py[2] = up; px[3] = cx + off; py[3] = lo;
        boolean pegs = t.tuning.midi.length == 4;
        for (int i = 0; i < 4; i++) {
            line(0xFF9A8F95, 7 * dp); c.drawLine(px[i], py[i], cx, py[i], p);
            line(0xFFE4DDE0, 2 * dp); c.drawLine(px[i], py[i] - 1.5f * dp, cx, py[i] - 1.5f * dp, p);
        }

        // Neck
        p.setStyle(Paint.Style.FILL);
        p.setShader(new LinearGradient(cx - nw, 0, cx + nw, 0, 0xFF6B3A1C, 0xFF4B2512, Shader.TileMode.CLAMP));
        c.drawRect(cx - nw, nut - 2 * dp, cx + nw, H, p);

        // Head: three soft bumps on top, narrowing to the nut
        path.reset();
        path.moveTo(l, top + 16 * s);
        path.quadTo(l + 2 * s, top + 2 * s, l + 22 * s, top + 5 * s);
        path.quadTo(cx - 14 * s, top - 7 * s, cx, top);
        path.quadTo(cx + 14 * s, top - 7 * s, r - 22 * s, top + 5 * s);
        path.quadTo(r - 2 * s, top + 2 * s, r, top + 16 * s);
        path.cubicTo(r - 3 * s, top + hh * 0.5f, r + 2 * s, top + hh * 0.8f, cx + nw, nut);
        path.lineTo(cx - nw, nut);
        path.cubicTo(l - 2 * s, top + hh * 0.8f, l + 3 * s, top + hh * 0.5f, l, top + 16 * s);
        path.close();
        p.setShader(new LinearGradient(l, top, r, nut, 0xFFDB9450, 0xFFA85F2A, Shader.TileMode.CLAMP));
        c.drawPath(path, p);
        c.save(); c.clipPath(path);
        line(0x22572508, 1.6f * dp);
        for (int i = 0; i < 7; i++) {
            float x = l + hw * (i + 0.5f) / 7;
            Path g = new Path(); g.moveTo(x, top - 9 * s);
            g.cubicTo(x + 8 * s, top + hh * 0.3f, x - 9 * s, top + hh * 0.6f, x + 4 * s, nut);
            c.drawPath(g, p);
        }
        line(0x33FFFFFF, 5 * dp); c.drawPath(path, p);
        c.restore();

        // Nut and strings
        fill(0xFFFFF6E9); c.drawRoundRect(cx - nw - 2 * dp, nut - 5 * dp, cx + nw + 2 * dp, nut + 4 * dp, 2 * dp, 2 * dp, p);
        for (int i = 0; i < 4; i++) {
            float sx = cx + (i < 2 ? -1 : 1) * hw * (i == 0 || i == 3 ? 0.27f : 0.2f), sy = py[i];
            float nx = cx + nw * (-0.75f + 0.5f * i);
            boolean on = t.active && t.string == i;
            float a = on && motion ? (float) Math.sin(wobble * 1.7f) * Math.min(1, level * 14) * 5 * dp : 0;
            line(on ? 0xFFFFFFFF : 0xFFFBE9D6, (on ? 3 : 2.2f) * dp);
            Path g = new Path(); g.moveTo(sx, sy);
            g.quadTo((sx + nx) / 2 + a, (sy + nut) / 2, nx, nut);
            g.quadTo(nx - a, (nut + H) / 2, nx, H);
            c.drawPath(g, p);
            fill(0xFF8D8288); c.drawCircle(sx, sy, 7.5f * dp, p);
            fill(0xFFF4EFF1); c.drawCircle(sx - 1 * dp, sy - 1.5f * dp, 4.5f * dp, p);
        }

        // Knobs
        for (int i = 0; i < 4; i++) {
            boolean on = pegs && (t.lock == i || (t.active && t.string == i)), ok = pegs && t.tuned[i];
            fill(0x33000000); c.drawCircle(px[i], py[i] + 3 * dp, R, p);
            fill(ok ? 0xFF00796D : 0xFFFFF6E9); c.drawCircle(px[i], py[i], R, p);
            if (on) { line(0xFFD92B6A, 4 * dp); c.drawCircle(px[i], py[i], R + 1 * dp, p); }
            if (pegs) text(c, Tuning.note(t.tuning.midi[i]), px[i], py[i] + R * 0.34f, R, ok ? 0xFFFFFFFF : 0xFF4A1030);
        }

        face(c, cx, top + hh * 0.25f, s);
        bow(c, cx + half * bow, railY + joy * 9 * dp, dp * (1.05f + 0.35f * joy), joy);
        if (more) postInvalidateOnAnimation();
    }

    private void face(Canvas c, float x, float y, float s) {
        int dark = 0xFF4A1030;
        float look = t.active ? bow * 5 * s : 0;
        for (int d = -1; d <= 1; d += 2) {
            float ex = x + d * 19 * s;
            if (!t.active || joy > 0.6f) {      // asleep: lids down. Delighted: lids up
                float k = t.active ? -8 * s : 6 * s;
                line(dark, 3.6f * s); path.reset();
                path.moveTo(ex - 7 * s, y); path.quadTo(ex, y + k, ex + 7 * s, y); c.drawPath(path, p);
            } else {
                fill(dark); c.drawOval(ex - 6.5f * s, y - 8 * s, ex + 6.5f * s, y + 8 * s, p);
                fill(0xFFFFFFFF); c.drawCircle(ex + look * 0.6f - 1 * s, y - 4 * s, 2.7f * s, p);
            }
            fill(Color.argb((int) (110 + 120 * joy), 242, 110, 140));
            c.drawOval(ex + d * 10 * s - 6 * s, y + 9 * s, ex + d * 10 * s + 6 * s, y + 16 * s, p);
        }
        float my = y + 14 * s;
        if (t.active && joy > 0.6f) {
            fill(dark); path.reset(); path.moveTo(x - 9 * s, my - 2 * s);
            path.quadTo(x, my - 1 * s, x + 9 * s, my - 2 * s); path.cubicTo(x + 8 * s, my + 12 * s, x - 8 * s, my + 12 * s, x - 9 * s, my - 2 * s);
            c.drawPath(path, p);
            fill(0xFFF26E8C); c.drawOval(x - 4 * s, my + 2.5f * s, x + 4 * s, my + 7 * s, p);
        } else if (t.active && Math.abs(t.cents) > 25) {
            line(dark, 3 * s); path.reset(); path.moveTo(x - 6 * s, my + 3 * s); path.quadTo(x, my - 3 * s, x + 6 * s, my + 3 * s); c.drawPath(path, p);
        } else {
            line(dark, 3 * s); path.reset(); path.moveTo(x - 6 * s, my); path.quadTo(x, my + 6 * s, x + 6 * s, my); c.drawPath(path, p);
        }
    }

    private void bow(Canvas c, float x, float y, float u, float j) {
        for (int d = -1; d <= 1; d += 2) {
            path.reset(); path.moveTo(x, y);
            path.cubicTo(x + d * 12 * u, y - 20 * u, x + d * 27 * u, y - 20 * u, x + d * 27 * u, y - 9 * u);
            path.quadTo(x + d * 24 * u, y, x + d * 27 * u, y + 9 * u);
            path.cubicTo(x + d * 26 * u, y + 18 * u, x + d * 12 * u, y + 16 * u, x, y);
            fill(d < 0 ? 0xFFE8407C : 0xFFD92B6A); c.drawPath(path, p);
            line(0xFFA81A4E, 2 * u); c.drawLine(x + d * 8 * u, y, x + d * 18 * u, y - 4 * u, p);
            c.drawLine(x + d * 8 * u, y + 1 * u, x + d * 17 * u, y + 5 * u, p);
        }
        fill(0xFFA81A4E); c.drawRoundRect(x - 6.5f * u, y - 7.5f * u, x + 6.5f * u, y + 7.5f * u, 5 * u, 5 * u, p);
        fill(0xFFF26E9A); c.drawOval(x - 4 * u, y - 5 * u, x + 1 * u, y - 1 * u, p);
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        if (e.getAction() == MotionEvent.ACTION_DOWN) return true;
        if (e.getAction() == MotionEvent.ACTION_UP && t.tuning.midi.length == 4) {
            int hit = -1; double best = 38 * dp;
            for (int i = 0; i < 4; i++) {
                double d = Math.hypot(e.getX() - px[i], e.getY() - py[i]);
                if (d < best) { best = d; hit = i; }
            }
            if (hit >= 0 && onPeg != null) { performClick(); onPeg.tap(hit); }
        }
        return true;
    }
    @Override public boolean performClick() { return super.performClick(); }
}
