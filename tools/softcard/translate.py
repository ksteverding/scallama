#!/usr/bin/env python3
"""Makes ordinary C++ of a preprocessed kernel source (stdin to stdout):
an assembly statement becomes a call of the function named after its instruction (device.h), a
shared variable is announced to the driver, and every kernel gets an entry in a table."""
import re
import sys


def closing(text, at, opening, close):
    """The index after the bracket that closes the one at `at`; strings are passed over."""
    depth, i = 0, at
    while i < len(text):
        c = text[i]
        if c == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c == opening:
            depth += 1
        elif c == close:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    sys.exit(f"translate.py: no {close} for the {opening} in: {text[at:at + 80]!r}")


def parts(text, separator):
    """`text` split at `separator` outside brackets and strings. The colons of an assembly
    statement stand there too, and `::` is two of them with nothing between."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c == '"':
            i += 1
            while text[i] != '"':
                i += 2 if text[i] == "\\" else 1
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == separator and depth == 0:
            out.append(text[start:i])
            start = i + 1
        i += 1
    return out + [text[start:]]


# The least compute capability, times a hundred, of the instructions that not every card has, as NVIDIA's assembler
# (ptxas 13.1) names it when it refuses one.
LEAST = {"dp4a.": 610, "dp2a.": 610, "atom.acq_rel.": 700, "ldmatrix.": 750, "movmatrix.": 750, "cp.async.": 800, "mma.": 800, "max.NaN.": 800}


def assembly(body):
    fields = parts(body, ":")
    template = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', fields[0])).replace("\\n", " ").replace("\\t", " ")
    operands = []
    for field in fields[1:3]:
        for one in parts(field, ","):
            if one.strip():
                operands.append(one[one.index("(", one.index('"', one.index('"') + 1)):].strip())
    calls = []
    for line in filter(None, (x.strip() for x in template.split(";"))):
        code, _, rest = line.partition(" ")

        def argument(text):
            text = text.strip()
            inside = re.fullmatch(r"\[\s*%(\d+)\s*(?:\+\s*(\w+)\s*)?\]", text)
            if inside:
                return f"soft::at({operands[int(inside[1])]}, {inside[2] or 0})"
            return re.sub(r"%(\d+)", lambda m: operands[int(m[1])], text)

        arguments = [argument(a) for a in rest.replace("{", "").replace("}", "").split(",") if a.strip()]
        calls += [f"soft::since<{least}>()" for start, least in LEAST.items() if code.startswith(start)]
        calls.append(f"ptx_{re.sub(r'[^A-Za-z0-9]', '_', code)}({', '.join(['__builtin_LINE()'] + arguments)})")
    return "(" + ", ".join(calls or ["(void)0"]) + ")"


def shared(text, at):
    """The statement of a shared variable from `at`, and the names it declares."""
    i, depth = at, 0
    while text[i] != ";" or depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    declared = text[at:i]
    flat = re.sub(r"\{.*\}", " ", declared, flags=re.S)
    flat = re.sub(r"__attribute__\s*\(\(.*?\)\)\s*\)", " ", flat, flags=re.S)
    while re.search(r"<[^<>]*>", flat):
        flat = re.sub(r"<[^<>]*>", " ", flat)
    names = [re.search(r"(\w+)\s*(?:\[.*)?$", one.strip(), re.S)[1] for one in parts(flat, ",")]
    return declared, names, i + 1


def fenced(declared, names):
    """Each shared variable between two fences, so that the driver sees a write past its end or before its start."""
    each = parts(declared, ",")
    if len(each) != len(names):
        sys.exit(f"translate.py: the variables {names} in: {declared!r}")
    own = [one[re.search(rf"\b{name}\s*(?:\[.*)?$", one.strip() if k else one.rstrip(), re.S).start():] if k == 0 else one for k, (one, name) in enumerate(zip(each, names))]
    kind = each[0].rstrip()[:-len(own[0].rstrip())]
    for one, name in zip(own, names):
        yield (f"static struct {{ soft::Fence soft_before; {kind} {one}; soft::Fence soft_after; }} soft_{name}; static auto& {name} = soft_{name}.{name}; "
               f"soft_runtime->shared(&soft_{name}, sizeof soft_{name}, \"{name}\");")


def translate(text):
    out, i, line_start = [], 0, re.compile(r"\b(asm|__soft_shared__)\b")
    while m := line_start.search(text, i):
        out.append(text[i:m.start()])
        if m[1] == "asm":
            start = text.index("(", m.end())
            end = closing(text, start, "(", ")")
            out.append(assembly(text[start + 1:end - 1]))
            i = end
        elif re.search(r"\bextern\s+$", text[max(0, m.start() - 12):m.start()]):
            # Shared memory whose size the launch gives: the driver has the room for it.
            declared, names, i = shared(text, m.end())
            out[-1] = re.sub(r"\bextern\s+$", "", out[-1])
            kind = declared[:declared.rindex(names[0])]
            out.append(f"{kind}* const {names[0]} = ({kind}*)soft_room;")
        else:
            declared, names, i = shared(text, m.end())
            out.append(" ".join(fenced(declared, names)))
    out.append(text[i:])
    text = "".join(out)
    kernels = sorted(set(re.findall(r"__soft_global__\s+void\s+(\w+)\s*\(", text)))
    text = re.sub(r"\b__soft_global__\b", "", text)
    table = ", ".join(f'soft::Entry<&{k}>::of("{k}")' for k in kernels)
    return f"{text}\nextern \"C\" {{ extern const soft::Kernel soft_kernels[] = {{{table}{', ' if kernels else ''}{{nullptr, nullptr, 0, nullptr}}}}; }}\n"


if __name__ == "__main__":
    sys.stdout.write(translate(sys.stdin.read()))
