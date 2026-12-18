# JNA (Phonon): without these a minified release build fails when it loads the library.
-keep class com.sun.jna.** { *; }
-keep class * implements com.sun.jna.** { *; }
-dontwarn java.awt.**
# JNI: called by name from chopstick_llama.cpp and libmoonshine-jni.so.
-keep class ai.chopstick.android.LlamaJni { *; }
-keep class ai.chopstick.android.LlamaJni$* { *; }
-keep class ai.moonshine.voice.** { *; }
