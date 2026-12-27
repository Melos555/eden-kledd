package app.plink.uke;
import android.graphics.*; import android.view.View; import java.io.*; import org.junit.*; import org.junit.runner.RunWith;
import org.robolectric.*; import org.robolectric.annotation.*;
@RunWith(RobolectricTestRunner.class) @GraphicsMode(GraphicsMode.Mode.NATIVE)
public class ShotTest {
  void shot(MainActivity a,String n)throws Exception{
    View v=a.getWindow().getDecorView(); a.view.settle();
    Bitmap b=Bitmap.createBitmap(v.getWidth(),v.getHeight(),Bitmap.Config.ARGB_8888); v.draw(new Canvas(b));
    try(OutputStream o=new FileOutputStream("../shots/"+n+".png")){b.compress(Bitmap.CompressFormat.PNG,100,o);}
  }
  void run(String pre)throws Exception{
    MainActivity a=Robolectric.buildActivity(MainActivity.class).setup().get();
    shot(a,pre+"noperm");
    Shadows.shadowOf(RuntimeEnvironment.getApplication()).grantPermissions("android.permission.RECORD_AUDIO");
    a.onRequestPermissionsResult(1,null,null); shot(a,pre+"idle");
    Tracker t=a.tracker; long n=1000;
    for(int i=0;i<10;i++)a.heard(385f,.05f,n+=23); shot(a,pre+"flat");
    a.view.onPeg.tap(0);
    for(int i=0;i<40;i++)a.heard(392f,.05f,n+=23); shot(a,pre+"tuned");
    a.finish();
  }
  @Test @Config(sdk=34,qualifiers="w400dp-h860dp-xhdpi") public void day()throws Exception{run("d_");}
  @Test @Config(sdk=34,qualifiers="w360dp-h600dp-night-xhdpi") public void night()throws Exception{run("n_");}
}
