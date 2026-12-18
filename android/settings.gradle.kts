pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}
rootProject.name = "chopstick-android"
include(":core")       // pure Kotlin/JVM: config, turn detection, chunking, the stream engine
include(":chopstick")  // Android library: Moonshine, llama.cpp (JNI) and Phonon adapters
include(":sample")     // microphone + speaker glue, not part of the port
include(":app")        // the demo app: downloads the weights on first launch, then talks
