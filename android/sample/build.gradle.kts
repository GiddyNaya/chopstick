import org.jetbrains.kotlin.gradle.dsl.JvmTarget

// Not part of the port: microphone and speaker glue for a ChopstickStream, kept in its own
// module so that it is compiled, and so that the library itself touches no audio device.
plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ai.chopstick.sample"
    compileSdk = 36

    defaultConfig {
        minSdk = 26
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
    // Only the core: the sample works with any Chopstick, however it was loaded.
    implementation(project(":core"))
    implementation("androidx.annotation:annotation:1.9.1")
}
