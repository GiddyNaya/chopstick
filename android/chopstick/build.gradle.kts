import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// -PllamaCppDir=/path/to/llama.cpp builds an existing checkout instead of fetching the pinned tag.
// -PllamaCppTag=bNNNN fetches another tag. -PllamaArmArch= (empty) builds for baseline ARMv8.0.
val llamaCppDir = (findProperty("llamaCppDir") as String?) ?: ""
val llamaCppTag = (findProperty("llamaCppTag") as String?) ?: "b13465"
val llamaArmArch = (findProperty("llamaArmArch") as String?) ?: "armv8.2-a+dotprod+fp16"

android {
    namespace = "ai.chopstick.android"
    compileSdk = 36
    ndkVersion = "29.0.14206865"

    defaultConfig {
        minSdk = 26
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")
        ndk {
            // libptts_ffi.so needs 64 bits; Moonshine also ships x86_64 and armeabi-v7a.
            abiFilters += listOf("arm64-v8a")
        }
        externalNativeBuild {
            cmake {
                targets += "chopstick_llama"
                arguments += listOf(
                    "-DCMAKE_BUILD_TYPE=Release", // llama.cpp unoptimized is unusable, also in debug AARs
                    "-DANDROID_STL=c++_static",
                    "-DLLAMA_CPP_TAG=$llamaCppTag",
                    "-DLLAMA_CPP_DIR=$llamaCppDir",
                    "-DCHOPSTICK_ARM_ARCH=$llamaArmArch",
                    // One download shared by every variant and ABI.
                    "-DFETCHCONTENT_BASE_DIR=${rootProject.projectDir}/third_party/_deps",
                )
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release {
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
    api(project(":core"))

    // Moonshine: speech to text + VAD (bundles libmoonshine*.so and ONNX Runtime).
    implementation("ai.moonshine:moonshine-voice:0.1.6")
    // Phonon is called through JNA, as in xn-ptts/android/PhononTTS.kt.
    implementation("net.java.dev.jna:jna:5.17.0@aar")

    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}
