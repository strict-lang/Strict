# Strict.Regex
Regular expressions for texts a user or a tool hands in. Strict's own parsing (Json, Xml, the compiler) does not need them, and code should not use them when `Text` methods (`StartsWith`, `IndexOf`, `Split`, `Replace`) are enough.

```
Regex("-?\\d+(\\.\\d+)?").FindAll("1, 22 and 3.5") is ("1", "22", "3.5")
Regex("(\\w+)=(\\w*)").Groups("set name=Strict") is ("name", "Strict")
```

Use IsMatch for a search. Anchor with ^ and $ for a full match. Find returns the first match or empty text.
Replace expands $0 through $9. Invalid patterns return RegexParser.InvalidPattern.
The RE2 subset excludes lookaround and backreferences. Keep one Regex for repeated searches.

Supported forms include literals, `.` (anything but a new line), classes `[a-z_]`, `[^...]` (a `]` right after `[` or `[^` is literal), `\d \w \s` and `\D \W \S` outside classes, `\t \n \r`, `\` before any other character for that character, groups `(...)` and `(?:...)`, `|`, `* + ?` and `{n}`, `{n,}`, `{n,m}`, each made lazy by a trailing `?`, and the anchors `^` and `$`.
