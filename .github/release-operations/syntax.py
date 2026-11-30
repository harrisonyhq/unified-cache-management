"""Structured Markdown syntax for the Release Checklist."""

import hashlib
import re
from datetime import date

VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:rc\d+)?(?:[-+][A-Za-z0-9.-]+)?\Z")
REF_RE = re.compile(
    r"(?<![\w/])(?:https://github\.com/([\w.-]+/[\w.-]+)/issues/|"
    r"(?:([\w.-]+/[\w.-]+))?#)(\d+)\b"
)
MARKDOWN_LINK_RE = re.compile(
    r"\[(?P<label>(?:\\.|[^\]\\])*)\]\([ \t]*(?P<url>[^\s()]*?)[ \t]*\)$"
)
ISSUE_URL_RE = re.compile(
    r"https://github\.com/[\w.-]+/[\w.-]+/issues/[1-9]\d*(?:[?#][^\s]*)?\Z"
)
PR_URL_RE = re.compile(
    r"https://github\.com/([\w.-]+/[\w.-]+)/pull/([1-9]\d*)/?(?:[?#]\S*)?\Z",
    re.I,
)
PR_REFERENCE_RE = re.compile(r"#([1-9]\d*)\Z")
PENDING_REQUIREMENTS = "Pending Requirements"


class OperationError(ValueError):
    pass


def issue_reference(value, repository):
    link = MARKDOWN_LINK_RE.fullmatch(value.strip())
    if link:
        value = link["url"]
    matches = list(REF_RE.finditer(value))
    if len(matches) != 1:
        raise OperationError("Expected one Issue reference: " + value)
    match = matches[0]
    target = match[1] or match[2] or repository
    if target.lower() != repository.lower():
        raise OperationError("Cross-repository Issue reference: " + target)
    number = int(match[3])
    if number <= 0:
        raise OperationError("Issue numbers must be positive")
    return number


def pull_request_reference(line, repository):
    value = line.strip()
    link = MARKDOWN_LINK_RE.fullmatch(value)
    if link:
        value = link["url"]
    if value.startswith("<") and value.endswith(">"):
        value = value[1:-1]
    if match := PR_REFERENCE_RE.fullmatch(value):
        return int(match[1])
    match = PR_URL_RE.fullmatch(value)
    if match and match[1].lower() == repository.lower():
        return int(match[2])
    return None


def split_requirement_reference(value, repository):
    """Split a trailing reference; the URL is authoritative for Markdown links."""
    match = MARKDOWN_LINK_RE.search(value)
    if match:
        prefix = value[: match.start()].rstrip()
        label, url = match["label"], match["url"]
        if url and not (ISSUE_URL_RE.fullmatch(url) or re.fullmatch(r"#\d+", url)):
            raise OperationError(
                "Use a GitHub Issue URL or #number as the link destination"
            )
        number = issue_reference(url, repository) if url else None
        return prefix, number, label if url or not prefix else None, match.start()
    match = re.search(r"\[([^\[\]]*)\]$", value)
    if match:
        reference = match[1].strip()
        if reference and not (
            re.fullmatch(r"#\d+", reference) or ISSUE_URL_RE.fullmatch(reference)
        ):
            raise OperationError(
                "Use #number or an Issue URL to reference an existing Issue"
            )
        return (
            value[: match.start()].rstrip(),
            issue_reference(reference, repository) if reference else None,
            None,
            match.start(),
        )
    match = re.search(r"(?<!\S)(https://\S+|(?:[\w.-]+/[\w.-]+)?#\d+)$", value)
    if match:
        reference = match[1]
        if reference.startswith("https://") and not ISSUE_URL_RE.fullmatch(reference):
            raise OperationError("Use a complete GitHub Issue URL")
        return (
            value[: match.start()].rstrip(),
            issue_reference(reference, repository),
            None,
            match.start(),
        )
    return value, None, None, len(value)


def mask_bot_regions(body):
    body = re.sub(
        r"<!-- ucm-release-(navigation|overview|command|check|attention|delivery|plan):start -->"
        r".*?<!-- ucm-release-\1:end -->",
        lambda m: "\n" * m[0].count("\n"),
        body,
        flags=re.S,
    )
    return re.sub(
        r"<!-- ucm-requirement-template\b.*?-->",
        lambda m: "\n" * m[0].count("\n"),
        body,
        flags=re.S,
    )


def sections(body):
    lines = body.splitlines()
    heads = [
        (i, line[4:])
        for i, line in enumerate(mask_bot_regions(body).splitlines())
        if line.startswith("### ")
    ]
    found = {}
    for pos, (start, name) in enumerate(heads):
        if name in found:
            raise OperationError(f"Line {start + 1}: duplicate section {name}")
        end = heads[pos + 1][0] if pos + 1 < len(heads) else len(lines)
        found[name] = (start + 1, end)
    return lines, found


def person(value, location):
    if not value or value == "TBD":
        return None
    if not re.fullmatch(r"@[A-Za-z0-9][A-Za-z0-9-]*", value):
        raise OperationError(f"{location}: use one @username or leave blank")
    return value[1:]


def pending_blocks(body):
    lines, found = sections(body)
    if PENDING_REQUIREMENTS not in found:
        return lines, []
    start, end = found[PENDING_REQUIREMENTS]
    visible = mask_bot_regions(body).splitlines()
    starts = [i for i in range(start, end) if visible[i].startswith("- ")]
    if any(visible[i].strip() for i in range(start, starts[0] if starts else end)):
        raise OperationError(f"Line {start + 1}: requirements must start with '- '")
    result = []
    for pos, first in enumerate(starts):
        last = starts[pos + 1] if pos + 1 < len(starts) else end
        result.append((first, last))
    return lines, result


def parse_pending_requirements(body, repository):
    lines, ranges = pending_blocks(body)
    entries, keys = [], set()
    for first, last in ranges:
        location = f"Pending requirement at line {first + 1}"
        fields = {}
        current = None
        for line in lines[first + 1 : last]:
            match = re.fullmatch(r"  (assignee|description|prs):[ ]*(.*)", line)
            if match:
                current = match[1]
                if current in fields:
                    raise OperationError(f"{location}: duplicate {current} field")
                fields[current] = [match[2].strip()]
            elif line.startswith("    ") and current in ("description", "prs"):
                fields[current].append(line[4:])
            elif not line.strip():
                if current == "description":
                    fields[current].append("")
            else:
                raise OperationError(
                    f"{location}: use two spaces for fields and four for continuation lines"
                )

        source_title = lines[first][2:].strip()
        if re.match(r"^\[[ xX]\](?:\s|$)", source_title):
            raise OperationError(f"{location}: start with '- Title' or '- #Issue'")
        prefix, number, label, _ = split_requirement_reference(source_title, repository)
        title = prefix or label or (f"Issue #{number}" if number else "")
        if not title or len(title) > 256:
            raise OperationError(f"{location}: provide a title of up to 256 characters")
        key = (
            f"issue-{number}"
            if number
            else "new-" + hashlib.sha256(title.encode()).hexdigest()[:20]
        )
        if key in keys:
            raise OperationError(f"{location}: duplicate Issue reference or title")
        keys.add(key)
        description = "\n".join(fields.get("description", [])).strip("\n")
        if number is not None and description:
            raise OperationError(
                f"{location}: edit the existing Issue's description directly"
            )
        entry = {
            "key": key,
            "number": number,
            "title": title,
            "description": description,
            "developer": person(fields.get("assignee", [""])[0], location),
        }
        requested = set()
        value = " ".join(fields.get("prs", [])).strip()
        for reference in value.split(",") if value else ():
            pr = pull_request_reference(reference, repository)
            if pr is None:
                raise OperationError(
                    f"{location}: separate same-repository PR numbers or URLs with commas"
                )
            requested.add(pr)
        entry["requested_prs"] = sorted(requested)
        entries.append(entry)
    return entries


def clear_pending_requirements(body):
    _, ranges = pending_blocks(body)
    if not ranges:
        return body
    lines = body.splitlines(keepends=True)
    visible = mask_bot_regions(body).splitlines()
    start, end = ranges[0][0], ranges[-1][1]
    last = max(i for i in range(start, end) if visible[i].strip())
    retained = []
    for i in range(start, last + 1):
        if lines[i].strip() and not visible[i].strip():
            retained.append(lines[i])
    return "".join(lines[:start] + retained + lines[last + 1 :])


def parse_release(body, repository):
    body = mask_bot_regions(body)
    lines, found = sections(body)
    if "Release Information" not in found:
        raise OperationError(
            "Missing '### Release Information'; use the Release Checklist template"
        )
    start, end = found["Release Information"]
    info = {}
    allowed = {
        "version",
        "branch",
        "release_manager",
        "test_lead",
        "release_date",
    }
    for i in range(start, end):
        if not lines[i].strip():
            continue
        match = re.fullmatch(r"([a-z_]+):[ ]*(.*)", lines[i])
        if match and match[1] == "goal":
            continue  # Read existing checklists while dropping the retired field.
        if not match or match[1] not in allowed or match[1] in info:
            raise OperationError(f"Line {i + 1}: invalid or duplicate release field")
        info[match[1]] = match[2].strip()
    if not VERSION_RE.fullmatch(info.get("version", "")):
        raise OperationError("version: use a version such as 0.12.0")
    for role in ("release_manager", "test_lead"):
        person(info.get(role, ""), role)
    if not info.get("branch"):
        raise OperationError("branch: specify the release branch")
    if info.get("release_date") not in (None, "", "TBD"):
        try:
            date.fromisoformat(info["release_date"])
        except ValueError:
            raise OperationError("release_date: use YYYY-MM-DD or TBD") from None
    return {
        "version": info["version"],
        "metadata": info,
        "entries": parse_pending_requirements(body, repository),
        "has_pending_section": PENDING_REQUIREMENTS in found,
    }
