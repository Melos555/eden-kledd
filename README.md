# Plink

A ukulele tuner for Android. A bow slides along a rail and lands on the uke's head when the string is in tune.

- The microphone is its only permission. It has no internet permission, so it cannot send anything anywhere.
- No ads, no accounts, no libraries. Plain Java, one screen.
- Tunings: standard, low G, D tuning, half step down, baritone, and any note.

`build.sh` builds it, and pushing to a `kledd-tuner*` branch builds it on GitHub Actions.

Signing: add a `PLINK_KEYSTORE` secret (a base64 keystore: alias `plink`, password `plink-uke`) to give every build the same signature, so new versions install over old ones. Without it each build gets a throwaway key and the old app has to be uninstalled first.
