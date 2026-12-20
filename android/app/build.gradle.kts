import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// The demo app. The APK holds the code and the three native runtimes, not the weights: those
// (about 850 MB) are downloaded from Hugging Face on first launch.
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.chopstick.demo"
    compileSdk = 36

    defaultConfig {
        applicationId = "ai.chopstick.demo"
        minSdk = 26
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
        ndk {
            // libptts_ffi.so and libchopstick_llama.so are built for arm64 only.
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        // Only the debug build is meant to be used: it is signed with the standard debug key,
        // which is all a sideloadable demo needs. There is no release keystore.
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(project(":chopstick")) // brings :core with it
}
