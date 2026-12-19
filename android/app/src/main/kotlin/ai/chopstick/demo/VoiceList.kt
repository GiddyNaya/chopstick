package ai.chopstick.demo

import android.content.Context
import android.util.Log
import java.io.File
import org.json.JSONArray

/**
 * The speaker picker's entries: the voices grouped as in the web demo ("American", "British",
 * "Characters"), each labelled with its gender when it has one. The grouping comes from
 * `tts/voices.json` in the model directory, which is read once and kept.
 */
object VoiceList {
    /** A row of the picker: a group heading ([name] is null) or a voice. */
    class Row(val name: String?, val label: String)

    private class Meta(val name: String, val locale: String, val gender: String)

    private val groupNames = mapOf("en-us" to "American", "en-gb" to "British", "characters" to "Characters")
    private var meta: List<Meta>? = null // null: not read yet; empty: missing or unreadable

    private fun read(context: Context): List<Meta> {
        meta?.let { return it }
        val list = ArrayList<Meta>()
        try {
            val array = JSONArray(File(ModelDownloader.modelDir(context.applicationContext), "tts/voices.json").readText())
            for (i in 0 until array.length()) {
                val o = array.getJSONObject(i)
                val gender = if (o.isNull("gender")) "" else o.optString("gender")
                list.add(Meta(o.getString("name"), o.optString("locale"), gender))
            }
        } catch (e: Exception) {
            Log.w(ModelDownloader.TAG, "no voice descriptions: $e")
            list.clear()
        }
        meta = list
        return list
    }

    /**
     * The rows for [voices], in the order of voices.json under their groups' headings; voices
     * the file does not know come last, under "Other". Without the file: the plain list.
     */
    fun rows(context: Context, voices: List<String>): List<Row> {
        val known = read(context)
        if (known.isEmpty()) return voices.map { Row(it, it) }
        val groups = LinkedHashMap<String, ArrayList<Row>>()
        val listed = HashSet<String>()
        for (m in known) {
            if (m.name !in voices || !listed.add(m.name)) continue
            val group = groupNames[m.locale] ?: m.locale.ifEmpty { "Other" }
            groups.getOrPut(group) { ArrayList() }.add(Row(m.name, if (m.gender.isEmpty()) m.name else "${m.name} (${m.gender})"))
        }
        val rest = voices.filter { it !in listed }.map { Row(it, it) }
        if (rest.isNotEmpty()) {
            val other = groups.remove("Other") ?: ArrayList() // always the last group
            other.addAll(rest)
            groups["Other"] = other
        }
        val rows = ArrayList<Row>()
        for ((group, members) in groups) {
            rows.add(Row(null, group))
            rows.addAll(members)
        }
        return rows
    }
}
