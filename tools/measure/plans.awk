# Compare choices printed by bench. Times and their units change between
# runs, and a profile may be printed both before and after generation.
FNR == 1 {
    files++
    sample = FILENAME
    sub(/^.*\//, "", sample)
    sub(/^sample\./, "", sample)
}
/^(attention, |rows of |grouped [QFM]|one unseeded request: |Q4_K (singleton family|single-row kernels): |[QFBM][A-Z0-9_]+ [0-9]+ x [0-9]+: )/ {
    if (seen[files,$0]++) next
    if (!count[$0]++) order[++choices] = $0
    where[$0] = where[$0] (where[$0] ? ", " : "") sample
}
END {
    for (i = 1; i <= choices; i++) {
        line = order[i]
        if (count[line] == files) continue
        if (!shown++) print (model ? model " " : "") "printed kernel plans differ across " files " samples"
        print "  " where[line] "  " line
    }
}
