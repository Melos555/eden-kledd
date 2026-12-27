package app.plink.uke;

final class Tuning {
    final String name; final int[] midi;
    Tuning(String name, int... midi) { this.name = name; this.midi = midi; }

    static final Tuning[] ALL = {
        new Tuning("Standard (G C E A)", 67, 60, 64, 69),
        new Tuning("Low G (G C E A)", 55, 60, 64, 69),
        new Tuning("D tuning (A D F♯ B)", 69, 62, 66, 71),
        new Tuning("Half step down (F♯ B D♯ G♯)", 66, 59, 63, 68),
        new Tuning("Baritone (D G B E)", 50, 55, 59, 64),
        new Tuning("Any note (chromatic)")
    };
    private static final String[] N = {"C","C♯","D","D♯","E","F","F♯","G","G♯","A","A♯","B"};
    static String note(int midi) { return N[((midi % 12) + 12) % 12]; }
    static double hz(int midi, double a4) { return a4 * Math.pow(2, (midi - 69) / 12.0); }
}
