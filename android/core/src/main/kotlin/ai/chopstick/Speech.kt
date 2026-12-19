package ai.chopstick

private val ABBREVIATIONS = listOf("mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "e.g.", "i.e.", "etc.", "no.")

// White space as Python's `\s` sees it (Unicode). Spelled out, because `\s` is ASCII-only on the
// JVM and the flag that widens it there, (?U), is a syntax error in Android's ICU regex engine.
internal const val WS = "[\\s\\x1C-\\x1F\\u0085\\p{Z}]"

private val SENTENCE_END = Regex("[.!?]+[\"')\\]]*$WS")
private val CLAUSE_END = Regex("[,;:—–]$WS")

// Anything a 1B model might emit that should not be read aloud: markdown characters, and the
// emoji / symbol / dingbat ranges U+1F000..U+1FAFF and U+2600..U+27BF.
private val UNSPEAKABLE = Regex("[*_#`~|<>\\[\\]{}\\\\]|[\\x{1F000}-\\x{1FAFF}\\u2600-\\u27BF]")
private val SPACES = Regex("$WS+")

fun cleanForSpeech(text: String): String =
    SPACES.replace(UNSPEAKABLE.replace(text, ""), " ").trim()

/**
 * Cut a token stream into speakable chunks.
 *
 * Sentences are the unit, because a synthesizer fed word by word sounds like a list. The first
 * chunk may end at a clause so that audio starts sooner.
 *
 * Lengths are counted in UTF-16 units (Python counts code points); they differ only for text with
 * characters outside the BMP, and a cut never splits a surrogate pair.
 */
class SpeechChunker(firstMinChars: Int = 24, maxChars: Int = 220) {
    private var buf = ""
    private var first = true
    private val firstMin = firstMinChars
    private val max = maxChars

    fun push(delta: String): List<String> {
        buf += delta
        val out = ArrayList<String>()
        while (true) {
            val cut = findCut() ?: break
            val chunk = cleanForSpeech(buf.substring(0, cut))
            buf = buf.substring(cut)
            if (chunk.isNotEmpty()) {
                out.add(chunk)
                first = false
            }
        }
        return out
    }

    /**
     * The reply is being written more slowly than it is spoken and the speaker is about to run
     * out: stop waiting for the end of the sentence and return what there is, up to the last
     * clause, or else the last whole word. Null if that is fewer than [minChars].
     */
    fun cutEarly(minChars: Int): String? {
        val clause = CLAUSE_END.findAll(buf).lastOrNull()?.let { it.range.last + 1 } ?: 0
        val cut = if (clause >= minChars) clause else buf.trimEnd().lastIndexOf(' ') + 1
        if (cut < minChars) return null
        val chunk = cleanForSpeech(buf.substring(0, cut))
        if (chunk.length < minChars) return null
        buf = buf.substring(cut)
        first = false
        return chunk
    }

    fun flush(): List<String> {
        val chunk = cleanForSpeech(buf)
        buf = ""
        return if (chunk.isNotEmpty()) listOf(chunk) else emptyList()
    }

    private fun findCut(): Int? {
        for (m in SENTENCE_END.findAll(buf)) {
            val end = m.range.last + 1
            val head = buf.substring(0, end).trimEnd().lowercase()
            if (ABBREVIATIONS.none { head.endsWith(it) }) return end
        }
        if (first) {
            for (m in CLAUSE_END.findAll(buf)) {
                val end = m.range.last + 1
                if (end >= firstMin) return end
            }
        }
        if (buf.length > max) {
            val space = if (max > 0) buf.lastIndexOf(' ', max - 1) else -1
            var cut = if (space > 0) space + 1 else max
            if (cut in 1 until buf.length && buf[cut - 1].isHighSurrogate()) cut -= 1
            return if (cut > 0) cut else null
        }
        return null
    }
}
