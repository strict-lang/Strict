# Strict.Validators

`strict check <folder>` reports the file, line, rule and detail for each issue. It checks package cycles and runs unit tests.

| Limit | Exceptions |
|---|---|
| 120 characters per indented line | 240 for a constant. Unlimited for a flat constant list of single entries. |
| 10 leading test lines, 10 top-level plain assignments or constants, 10 other lines per method | Other lines include mutable, branches, loops, nested lines and the result. VM dispatch in Frame.Finish, Frame.Next and Execute has special line and member exemptions. |
| 18 methods, 15 members, 40 constants per type | Base types have no method cap. Content constructors allow 200 constants. |
| Nesting depth 5 | Generated folders scale applicable budgets by 10 and Content by 2. |
| 4 required parameters | Defaults do not count. Run allows command-line parameters of Text, Number, Boolean or Texts. No folder multiplier. |
| Names of 2 to 50 characters | x, y, z, X, Y, Z, W, Number.E and Key letters may be shorter. No folder multiplier. |

Outside Strict, a project can add programs under Validators. A rule takes `Run(files Texts) Number`, logs issues and returns their count.
See Examples/ProjectRule/Validators/GetPrefix.strict. A broken rule stops the check.
RuleQuarter tracks changes and rotates checks. See [development](../Development.md#validation) for baselines and suggestions.
