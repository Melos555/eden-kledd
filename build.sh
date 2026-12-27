#!/bin/bash
# Needs JDK 17+, Android build-tools 35 (BT) and platform 35 android.jar (AJ)
set -e
BT=${BT:-$HOME/sdk/bt/android-15}; AJ=${AJ:-$HOME/sdk/pl/android-35/android.jar}
rm -rf out; mkdir -p out/gen out/cls
$BT/aapt2 compile --dir res -o out/res.zip
$BT/aapt2 link -I $AJ --manifest AndroidManifest.xml --java out/gen -o out/base.apk out/res.zip --auto-add-overlay
javac -nowarn --release 11 -cp $AJ -d out/cls $(find src out/gen -name '*.java')
$BT/d8 --release --min-api 26 --lib $AJ --output out $(find out/cls -name '*.class')
(cd out && zip -q base.apk classes.dex)
$BT/zipalign -f 4 out/base.apk out/al.apk
[ -f plink.jks ] || keytool -genkeypair -keystore plink.jks -storepass plink-uke -alias plink -keyalg RSA -keysize 3072 -validity 20000 -dname CN=Plink
$BT/apksigner sign --ks plink.jks --ks-pass pass:plink-uke --out out/Plink.apk out/al.apk
$BT/apksigner verify -v out/Plink.apk | head -5
$BT/aapt2 dump permissions out/Plink.apk; ls -l out/Plink.apk
