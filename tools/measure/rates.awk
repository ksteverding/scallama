# A kept row contains model, median at one request, date, revision, medians at
# two and four requests, weight bytes, low/high/spread of the middle three at
# each width, the sample count, and `plain` for runs without prompt lookup. Older rows lack some of these.
function number(x) { return x ~ /^[0-9]+([.][0-9]+)?$/ }
function abs(x) { return x < 0 ? -x : x }
function cents(x) { return int(100*x + 0.5) }
function scatter(lo, hi) { return 100 * (hi - lo) / hi }
function consistent(lo, hi, med, pct) {
    return number(lo) && number(hi) && number(med) && number(pct) && lo+0 > 0 &&
        med+0 >= lo+0 && med+0 <= hi+0 && abs(scatter(lo, hi) - pct) <= 0.000501
}
# Round-off at an exact tolerance boundary is smaller than the displayed precision.
function exceeds(value, limit) { return value - limit > 1e-10 }
function medianColumn(n) { return n == 1 ? 2 : n == 2 ? 5 : 6 }
function lowColumn(n) { return n == 1 ? 8 : n == 2 ? 11 : 14 }
function refuse(message) { print message > "/dev/stderr"; bad=1 }
# A bench reports the widths WIDTHS (1,2,4 if not given); a row leaves the others empty.
BEGIN {
    if (mode != "bench") FS="\t"; OFS="\t"
    split(widths == "" ? "1,2,4" : widths, w, ","); for (k in w) asked[w[k]]=1
}
mode == "fixture" {
    if (!$1 || seen[$1]++) { refuse("missing or duplicate model: " $1); next }
    # Rows of 17 fields were timed with prompt lookup, whose gain depends on the text (14 December 2026).
    if (NF == 4 || NF == 13 || NF == 16 || NF == 17) { print $1 ": old format, record again" > "/dev/stderr"; next }
    valid=(NF == 18 && $17 == 5 && $18 == "plain" && $7 ~ /^[1-9][0-9]*$/ && length($3) && length($4))
    for (n=1; n<=4; n*=2) {
        i=lowColumn(n)
        if (!consistent($i, $(i+1), $(medianColumn(n)), $(i+2))) valid=0
    }
    if (!valid) refuse("invalid figures for " $1)
    else print
}
# A bench report is one file. Several files are one sample each of the same model, each from
# its own process (in a merge comparison taking turns with another build's): each file has to
# agree with itself, and the five samples are sorted together.
mode == "bench" && FNR == 1 { files++; delete taken; delete inFile }
mode == "bench" && /^Model weights:/ {
    if (weights++ >= files || $0 !~ /^Model weights: [1-9][0-9]* bytes$/ || (bytes && $3 != bytes)) bad=1
    bytes=$3
}
mode == "bench" && /^Generating for several requests at once,/ {
    if (header++ >= files || $0 != "Generating for several requests at once, " tokens " tokens each:") bad=1
}
mode == "bench" && /^ +[0-9]+ requests run / {
    n=$1
    if (header < files || summaries[n] >= files || !(n in asked) || $4 !~ /^[1-5]:$/ || taken[n,$4]++ ||
        NF!=6 || $6!="tokens/s" || $5 !~ /^[0-9]+([.][0-9][0-9]?)?$/ || $5+0<=0) { bad=1; next }
    # Insert by numeric rate, in this file and among all. Equal rates from different runs count separately.
    i=++inFile[n]
    while (i>1 && own[n,i-1]>$5+0) { own[n,i]=own[n,i-1]; i-- }
    own[n,i]=$5+0
    i=++count[n]
    while (i>1 && sample[n,i-1]>$5+0) { sample[n,i]=sample[n,i-1]; i-- }
    sample[n,i]=$5+0
}
mode == "bench" && /^  [0-9]+ requests:/ {
    n=$1
    if (!(n in asked) || summaries[n]++ >= files || NF!=14 || $4!="tokens/s" || $5!="in" || $6!="total" ||
        $7!="low" || $9!="high" || $11!="spread" || $13!="median" || !sub(/%$/, "", $12) ||
        !consistent($8,$10,$14,$12) || !number($3) || abs($3-$10)>0.050001) bad=1
    # The bench's own median of its runs, in hundredths as Bench.rates takes it.
    k=inFile[n]
    middle=k ? cents(own[n,int((k-1)/2)+1]) + cents(own[n,int(k/2)+1]) : 0
    if (!k || $8+0!=own[n,1] || $10+0!=own[n,k] || cents($14)!=int((middle+1)/2)) bad=1
}
mode == "compare" {
    split(before, kept, "\t")
    if (before != "" && ("b" $7) != ("b" kept[7])) {
        refuse($1 ": different weights under the same name, record again"); next
    }
    for (n=1; n<=4; n*=2) {
        i=lowColumn(n); j=medianColumn(n)
        if ($j == "") continue
        printf "%s, %d request(s): median %s tokens/s (middle three: low %s high %s spread %s%%)", $1,n,$j,$i,$(i+1),$(i+2)
        if (before != "") {
            delta=100*($j-kept[j])/kept[j]
            printf ", %s %s (%s, %s, middle-three spread %s%%), %+.2f%%", label,kept[j],kept[3],kept[4],kept[i+2],delta
        }
        if (n > 1) {
            if (comparison != "release" || before == "") print "  (information only)"
            else if (!exceeds(-delta, loss)) print "  within"
            else if (exceeds(-delta, scatter($i,$(i+1))) && exceeds(-delta, scatter(kept[i],kept[i+1]))) {
                print "  lost"; bad=1
            } else print "  not decisive"
            continue
        }
        if (before!="" && exceeds(-delta, loss)) {
            printf "  LOST"; bad=1
        } else if (exceeds(scatter($i,$(i+1)), loss) || (before!="" && exceeds(scatter(kept[i],kept[i+1]), loss))) {
            printf "  not decisive (scatter exceeds %s%%)",loss; noisy=1
        }
        print ""
    }
}
END {
    if (mode == "bench") {
        for (n=1; n<=4; n*=2) {
            if (!(n in asked)) { low[n]=high[n]=median[n]=pct[n]=""; continue }
            if (count[n]!=5 || summaries[n]!=files) bad=1
            low[n]=sprintf("%.2f",sample[n,2]); high[n]=sprintf("%.2f",sample[n,4])
            median[n]=sprintf("%.2f",sample[n,3]); pct[n]=sprintf("%.3f",high[n]+0>0 ? scatter(low[n],high[n]) : 0)
        }
        if (bad || !files || header!=files || weights!=files) refuse(model ": incomplete or contradictory bench figures")
        else print model,median[1],day,commit,median[2],median[4],bytes,low[1],high[1],pct[1],low[2],high[2],pct[2],low[4],high[4],pct[4],5,"plain"
    }
    if (bad) exit 1
    if (noisy) exit 4
}
