# Kotlin Overview

## Overview

This repo already uses **Gradle with Kotlin DSL** (`.gradle.kts`). The Java source code in `java/` and `indexer/` is a good candidate for migration to Kotlin because:

- Lombok is used extensively — Kotlin natively replaces everything it does
- The codebase is model-heavy — Kotlin `data class` is a significant improvement
- The Gradle DSL is already Kotlin, so the team already writes Kotlin
- Java 21 + Kotlin interop is excellent — migration can be done incrementally

> **Note on Maven:** Kotlin works with Maven via `kotlin-maven-plugin`, but this project already uses Gradle, which is the better fit for Kotlin.

---

## 1. Gradle: adding Kotlin to a module

In `java/build.gradle.kts` (and `indexer/build.gradle.kts`), replace the `java` plugin with the Kotlin one and add the Jackson Kotlin module (required for data classes to serialize/deserialize correctly):

**Before:**
```kotlin
plugins {
    java
    id("com.github.johnrengelman.shadow") version "8.1.1"
}
```

**After:**
```kotlin
plugins {
    kotlin("jvm") version "2.1.0"
    id("com.github.johnrengelman.shadow") version "8.1.1"
}
```

And in `dependencies {}`, remove Lombok and add the Jackson Kotlin module:
```kotlin
// Remove these:
// compileOnly("org.projectlombok:lombok:1.18.38")
// annotationProcessor("org.projectlombok:lombok:1.18.38")

// Add this:
implementation("com.fasterxml.jackson.module:jackson-module-kotlin:2.18.2")
```

---

## 2. Simple model class — `FhirTerminologyPackage`

The simplest case: pure `@Getter @Setter`, no logic.

**Java (23 lines):**
```java
@Getter
@Setter
public class FhirTerminologyPackage {
    private PackageManifest manifest;
    private PackageIndex index;
    private List<CodeSystem> codeSystemList = new ArrayList<>();
    private List<ValueSet> valueSetList = new ArrayList<>();
    private List<ConceptMap> conceptMapList = new ArrayList<>();
}
```

**Kotlin (8 lines):**
```kotlin
data class FhirTerminologyPackage(
    var manifest: PackageManifest? = null,
    var index: PackageIndex? = null,
    val codeSystemList: MutableList<CodeSystem> = mutableListOf(),
    val valueSetList: MutableList<ValueSet> = mutableListOf(),
    val conceptMapList: MutableList<ConceptMap> = mutableListOf(),
)
```

`data class` also gives `equals()`, `hashCode()`, `toString()`, and `copy()` for free.

---

## 3. Jackson model + static methods + logging — `NpmPackage`

This shows `@Getter`, `@Setter`, `@AllArgsConstructor`, `@NoArgsConstructor`, `@ToString`, `@Slf4j`, and Jackson annotations all replaced.

**Java (77 lines):**
```java
@Getter @Setter @AllArgsConstructor @NoArgsConstructor @ToString
@JsonIgnoreProperties(ignoreUnknown = true)
@JsonInclude(Include.NON_NULL)
@Slf4j
public class NpmPackage {

  public static NpmPackage load(Path packageJsonPath) throws IOException {
    return new ObjectMapper().readValue(packageJsonPath.toFile(), NpmPackage.class);
  }

  public static Path write(Path outputDirectory, NpmPackage packageManifest) throws IOException {
    Path packageManifestFile = outputDirectory.resolve(PACKAGE_FILE_NAME);
    log.debug("Writing package manifest to: " + packageManifestFile.toAbsolutePath());
    new ObjectMapper().writerWithDefaultPrettyPrinter()
        .writeValue(packageManifestFile.toFile(), packageManifest);
    return packageManifestFile;
  }

  private String name;
  private String version;
  @JsonSetter(nulls = Nulls.AS_EMPTY)
  private Map<String, String> dependencies;
  // ... 10 more fields
}
```

**Kotlin (~35 lines):**
```kotlin
@JsonIgnoreProperties(ignoreUnknown = true)
@JsonInclude(Include.NON_NULL)
data class NpmPackage(
    var name: String? = null,
    var version: String? = null,

    @JsonSetter(nulls = Nulls.AS_EMPTY)
    var dependencies: Map<String, String> = emptyMap(),

    var canonical: String? = null,
    var homepage: String? = null,
    var url: String? = null,
    var title: String? = null,
    var description: String? = null,
    var date: String? = null,
    var tfcVersion: String? = null,

    @JsonSetter(nulls = Nulls.AS_EMPTY)
    @JsonInclude(Include.NON_EMPTY)
    var fhirVersions: List<String> = emptyList(),

    var author: String? = null,

    @JsonSetter(nulls = Nulls.AS_EMPTY)
    @JsonInclude(Include.NON_EMPTY)
    var maintainers: List<Maintainer> = emptyList(),

    var license: String? = null,
    var type: FhirPackageType? = null,
    var jurisdiction: String? = null,
) {
    companion object {
        private val log = LoggerFactory.getLogger(NpmPackage::class.java)

        fun load(packageJsonPath: Path): NpmPackage =
            ObjectMapper().registerModule(KotlinModule.Builder().build())
                .readValue(packageJsonPath.toFile(), NpmPackage::class.java)

        fun write(outputDirectory: Path, packageManifest: NpmPackage): Path {
            val file = outputDirectory.resolve(PACKAGE_FILE_NAME)
            log.debug("Writing package manifest to: ${file.toAbsolutePath()}")
            ObjectMapper().registerModule(KotlinModule.Builder().build())
                .writerWithDefaultPrettyPrinter()
                .writeValue(file.toFile(), packageManifest)
            return file
        }
    }
}
```

Key things to note:
- `companion object` replaces `static` methods and `@Slf4j`
- Default parameter values (`= null`, `= emptyList()`) replace `@NoArgsConstructor` + field initializers
- `KotlinModule` must be registered so Jackson can handle the default-parameter constructors

---

## 4. Builder pattern — `PackageGeneration`

`@Builder` with a throwing constructor is the trickiest case. In Kotlin, named parameters replace builders entirely — callers use `PackageGeneration.create(packageName = "...", packageVersion = "...")`.

```kotlin
class PackageGeneration private constructor(
    private val canonical: String,
    private val packageVersion: String,
    private val packageName: String,
    private val packageTitle: String,
    private val packageDescription: String,
    private val packageAuthor: String,
    private val packageDate: Date?,
    private val templateDirectory: Path?,
) {
    private val ctx = FhirContext.forR4Cached()
    private val jsonParser = ctx.newJsonParser().setPrettyPrint(true)

    companion object {
        private val log = LoggerFactory.getLogger(PackageGeneration::class.java)

        fun create(
            packageName: String,
            packageVersion: String,
            canonical: String,
            packageTitle: String,
            packageDescription: String,
            packageAuthor: String = PACKAGE_AUTHOR,
            packageDate: Date? = null,
            templateDirectory: Path? = null,
        ): PackageGeneration {
            check(packageVersion.matches(PACKAGE_VERSION_PATTERN.toRegex())) {
                "Package version does not match the required pattern: $PACKAGE_VERSION_PATTERN"
            }
            check(packageName.matches(PACKAGE_NAME_PATTERN.toRegex())) {
                "Package name does not match the required pattern: $PACKAGE_NAME_PATTERN"
            }
            return PackageGeneration(canonical, packageVersion, packageName,
                packageTitle, packageDescription, packageAuthor, packageDate, templateDirectory)
        }
    }

    // ... methods stay largely the same
}
```

The `check()` function is idiomatic Kotlin for precondition validation — it throws `IllegalStateException`, or you can throw your custom exception directly.

---

## Summary

| Java pattern | Kotlin replacement | Lines saved |
|---|---|---|
| `@Getter @Setter` | Properties | ~50% |
| `@NoArgsConstructor @AllArgsConstructor` | Default parameter values | eliminates both |
| `@Builder` | Named parameters in factory function | eliminates builder class |
| `@ToString` | `data class` | free |
| `@Slf4j` | `companion object { val log = ... }` | 1 line |
| Lombok `compileOnly + annotationProcessor` | Removed entirely | 2 build lines |

## Recommended migration approach

1. Add `kotlin("jvm")` plugin to the submodule's `build.gradle.kts`
2. Convert one module at a time — start with `java/` which has the most model classes
3. Drop Lombok once the module is fully converted
4. Use IntelliJ's built-in **Code → Convert Java File to Kotlin File** for the mechanical parts
5. Manually clean up the result — IntelliJ's converter is good but not perfect, especially for `@Builder` and complex Jackson usage
