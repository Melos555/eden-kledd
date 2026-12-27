package app.plink.uke;
import org.junit.*; import java.util.*;
@org.junit.runner.RunWith(org.robolectric.RobolectricTestRunner.class) @org.robolectric.annotation.Config(sdk=34)
public class PitchTest {
  @Test public void accuracy(){
    int sr=44100; Pitch p=new Pitch(sr); Random r=new Random(1);
    double[][] mixes={{1,.5,.3,.15,.1},{.3,1,.5,.2,.1},{1,0,0,0,0},{.5,.4,1,.3,.2}};
    double worst=0; int miss=0,n=0,oct=0; long t0=System.nanoTime();
    for(Tuning t:Tuning.ALL)for(int m:t.midi)for(int d=-80;d<=80;d+=16)for(double[] a:mixes)for(double noise:new double[]{.005,.05}){
      double f=Tuning.hz(m,440)*Math.pow(2,d/1200.0); float[] b=new float[4096]; double ph=r.nextDouble()*6;
      for(int i=0;i<b.length;i++){double v=0,s=(double)i/sr;for(int k=0;k<5;k++)v+=a[k]*Math.exp(-s*(2+k))*Math.sin(2*Math.PI*f*(k+1)*s+ph*(k+1)*k);b[i]=(float)(.1*(v+noise*r.nextGaussian()));}
      float g=p.detect(b);n++; if(g==0){miss++;continue;} double c=Math.abs(Tracker.centsBetween(g,f)); if(c>100)oct++; else worst=Math.max(worst,c);
    }
    System.out.printf("n=%d miss=%d wrong=%d worst=%.2f cents, %.2f ms/frame%n",n,miss,oct,worst,(System.nanoTime()-t0)/1e6/n);
    float[] z=new float[4096]; int falseHits=0; for(int q=0;q<100;q++){for(int i=0;i<4096;i++)z[i]=(float)(.05*r.nextGaussian()); if(p.detect(z)>0)falseHits++;}
    System.out.println("noise false hits "+falseHits+"/100");
    // whole flow: slack C string tuned up; reference tone too
    Tracker k=new Tracker(); long now=0; int ticks=0;
    for(double c=-60;c<=0;c+=1){k.feed((float)(261.6256*Math.pow(2,c/1200)),now+=23);}
    for(int i=0;i<30;i++){k.feed(261.63f,now+=23); if(k.justTuned)ticks++;}
    System.out.println("string="+k.string+" tuned="+k.tuned[1]+" ticks="+ticks+" cents="+k.cents);
    for(int i=0;i<100;i++)k.feed(0,now+=23); System.out.println("idle after silence="+!k.active);
    short[] s=MainActivity.pluck(392); float[] b=new float[4096]; for(int i=0;i<4096;i++)b[i]=s[i+20000]/32768f; System.out.println("ref G reads "+p.detect(b));
    Assert.assertEquals(0,oct); Assert.assertTrue(worst<3);
  }
}
