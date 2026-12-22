#!/bin/bash
# Optional offline helper for a transferred Brainsight 2.5 bundle. It links only
# images whose SHA-256 matches plan.json, and uses only tools shipped with macOS.
# Only anatomy and user overlays have file bookmarks. Embedded surfaces and
# paint segmentations stay byte-for-byte intact in the new copy.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
if [[ -e LOCAL-DRAFT.bsproj || -L LOCAL-DRAFT.bsproj ]]; then
    echo "LOCAL-DRAFT.bsproj already exists. It will not be changed."
    exit 1
fi
# Check before looking for Swift, so images located by hand are checked too.
if [[ ! -f plan.json ]] || ! linked=$(sqlite3 -batch -bail -list -noheader -separator $'\t' :memory: "
    WITH plan(j) AS (SELECT CAST(readfile('plan.json') AS TEXT)),
    linked(f) AS (SELECT json_extract(j,'\$.anatomy') FROM plan UNION
        SELECT json_extract(value,'\$.file') FROM plan, json_each(j,'\$.overlays')
        WHERE json_extract(value,'\$.kind') IS NOT 'roi')
    SELECT f, (SELECT value FROM plan, json_each(j,'\$.images') WHERE key=f) FROM linked") || [[ -z "$linked" ]]; then
    echo "Could not read the image list in plan.json. Copy the whole bundle again. Nothing was linked." >&2
    exit 1
fi
bad=0
while IFS=$'\t' read -r file expected; do
    if [[ -z "$expected" ]]; then
        echo "plan.json has no hash for ${file:-an image}." >&2
    elif [[ ! -f "$file" ]]; then
        echo "Missing image: $file" >&2
    elif [[ "$(shasum -a 256 < "$file" | cut -d ' ' -f 1)" != "$expected" ]]; then
        echo "Image does not match the hash in plan.json: $file" >&2
    else
        continue
    fi
    bad=1
done <<< "$linked"
if (( bad )); then
    echo "Nothing was linked. Copy the whole bundle again before opening it in Brainsight." >&2
    exit 1
fi
echo "All linked images match plan.json."
if ! xcode-select -p >/dev/null 2>&1 || ! swift --version >/dev/null 2>&1; then
    echo "No Swift tools here. Use Brainsight 2.5 and locate these .nii files manually."
    exit 1
fi
# Stage a temporary SQLite copy and rewrite only ZFILEREFERENCE.ZBOOKMARK via Foundation.
tmp=$(mktemp -d .relink.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
cp DRAFT.bsproj "$tmp/local.sqlite"
chmod 600 "$tmp/local.sqlite"
sqlite3 -batch -bail "$tmp/local.sqlite" 'SELECT Z_PK,ZLASTKNOWNDISPLAYNAME FROM ZFILEREFERENCE ORDER BY Z_PK' > "$tmp/refs"
cat > "$tmp/relink.swift" <<'SWIFT'
import Foundation
struct Plan: Decodable {
    struct Overlay: Decodable { let file: String; let kind: String }
    let anatomy: String
    let overlays: [Overlay]
}
let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).resolvingSymlinksInPath()
let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf:root.appendingPathComponent("plan.json")))
let linked = [plan.anatomy] + plan.overlays.filter { $0.kind != "roi" }.map { $0.file }
var expected = Set(linked)
guard expected.count == linked.count else { exit(1) }
var updates = ["BEGIN IMMEDIATE;"]
while let line = readLine() {
    let pair = line.components(separatedBy:"|")
    guard pair.count == 2, let id = Int(pair[0]), expected.remove(pair[1]) != nil else { exit(1) }
    let url = root.appendingPathComponent(pair[1]).resolvingSymlinksInPath()
    guard url.lastPathComponent == pair[1], url.pathExtension == "nii",
          url.deletingLastPathComponent().path == root.path,
          try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { exit(1) }
    let data = try url.bookmarkData(options: [],
        includingResourceValuesForKeys: [.nameKey, .localizedNameKey, .parentDirectoryURLKey, .volumeURLKey],
        relativeTo: nil)
    var stale = false
    let resolved = try URL(resolvingBookmarkData:data, options:[.withoutUI,.withoutMounting],
                           relativeTo:nil, bookmarkDataIsStale:&stale)
    guard !stale, resolved.resolvingSymlinksInPath().path == url.path else { exit(1) }
    let hex = data.map { String(format:"%02x",$0) }.joined()
    updates.append("UPDATE ZFILEREFERENCE SET ZBOOKMARK=X'\(hex)' WHERE Z_PK=\(id);")
}
guard expected.isEmpty else { exit(1) }
print((updates+["COMMIT;"]).joined(separator:"\n"))
SWIFT
if ! swift "$tmp/relink.swift" < "$tmp/refs" > "$tmp/update.sql"; then
    echo "Failed to build local file bookmarks. DRAFT.bsproj and plan.json must list the same .nii files." >&2
    exit 1
fi
printf 'PRAGMA wal_checkpoint(TRUNCATE);\nPRAGMA journal_mode=DELETE;\n' >> "$tmp/update.sql"
sqlite3 -batch -bail "$tmp/local.sqlite" < "$tmp/update.sql" >/dev/null
rm -f "$tmp/local.sqlite-wal" "$tmp/local.sqlite-shm" "$tmp/local.sqlite-journal"
if [[ "$(sqlite3 -batch -bail "$tmp/local.sqlite" 'PRAGMA integrity_check')" != ok ]]; then
    echo "Relinked SQLite database failed PRAGMA integrity_check." >&2
    exit 1
fi
# Both system calls publish a complete file and refuse an existing destination,
# even if another process creates it between the initial check and publication.
if ! swift -e '
import Darwin
let source = CommandLine.arguments[1], destination = "LOCAL-DRAFT.bsproj"
if link(source, destination) != 0 && renamex_np(source, destination, UInt32(RENAME_EXCL)) != 0 {
    perror(destination)
    exit(1)
}' "$tmp/local.sqlite"; then
    echo "Could not publish LOCAL-DRAFT.bsproj without overwriting an existing file." >&2
    exit 1
fi
echo "Created LOCAL-DRAFT.bsproj. Open it in Brainsight 2.5. Verify image geometry before use."
