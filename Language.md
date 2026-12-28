# Strict Language Reference

Quick overview: [README.md](README.md) | Developer guide: [Development.md](Development.md)

## Rules worth knowing
- See [validator limits and exceptions](Validators/README.md). The VM loop is exempt: its per-instruction code `Frame.Finish`, `Frame.Next` and `Execute` has no line or member limit.
- Source uses printable ASCII and tabs. Load other text from a file or build it from code points.
- Split a long call after `(`. Put each argument one tab deeper on its own line. Align `)` with the opening line and continue the expression there.
- Precedence from loosest to tightest: `then`/`else`, `or`, `xor`, `and`, comparisons (`is`, `is not`, `is in`, `is not in`, `<`, `>`, `<=`, `>=`), `in`, `+`/`-`, `*`/`/`/`%` (left to right: `a % b / c` is `(a % b) / c`), `^`, `to`. A prefix `not` belongs to the one operand that follows it and needs no brackets inside `and`/`or` chains: `isOpen and not isLocked or isForced` is `(isOpen and (not isLocked)) or isForced`; negate a comparison with `is not`, `is not in` or brackets (`not (a < b)`).
- A conditional as one of several arguments needs brackets: `value.Substring(0, (isShort then 2 else 4))`.
- The condition of `if`, `else if`, `then` and `for as long as` is a Boolean, `strict check` refuses any other type (`ConditionMustBeBoolean`): write `if number % 2 is not 0`, not `if number % 2`.
- Constraints follow `with`: `has Width Number with value > 0`, `Run(frames = 0 with value >= 0)`. A value that does not fit is `Error("ConstraintNotMet: ...")`, an Error that a `from` returns stays that Error. The limit of an own type is checked wherever a value becomes one of it, also without a written conversion: results, arguments, members, defaults, changed variables, elements and values of lists and dictionaries (`Examples/Handing/LimitedPlaces.strict`). A calculation with such values gives the plain Number or Text, so `Percent(60) + Percent(70)` is 130 and only storing it as a `Percent` is refused. A Dictionary of plain values does not fit one of limited values (`ArgumentTypeMismatch`), only a type of whole bits like Byte cuts an existing number instead.
- A decimal is a Number with a step: `has price Number with Step 0.01` rounds every value going into it (half to even), also every place where a Number becomes an own type with a step (`Examples/Handing/RoundedPlaces.strict`, defaults and constants too: `RoundedDefaults.strict`, a default stands in front: `half = 0.7 with Step 0.5`), plain Number arithmetic stays binary. Only a Number has a step (`StepMustBeOnNumber`). A value out of decimal range produces `Error("DecimalOverflow")` on the call just like a `with` constraint: `Price(1e15) is Error`.
- Sums in a `for` may be added in any order (vectorized, parallel), compare sums of fractions with `IsNearlyEqual`.
- `(x)` is a list with one element, brackets around operators only group: `(5 + 3) * 2 is 16`.
- `and`, `or` and `xor` of Numbers are bitwise: `12 and 10 is 8`.
- Operators are methods and their argument is checked like a call argument: `2 - "a"` is `ArgumentTypeMismatch`, `"a" - 2` is `MethodNotFound` (Text has `+` and `<`). Comparing different types with `is` or `is in` is one too (`name is 3`, `3 is in names`). `+` with a Text on either side joins (`"x" + 2`, `2 + "x"`), a list joins only with `to Text`. A list takes elements and lists of its type with `+` and `-` (`names + 2` writes the number as text, a Range needs `to Numbers`), `*` and `/` need numbers in it, not `Number or Text`: `2 * (3, 4)` is an `ArgumentTypeMismatch`, write `(3, 4) * 2`. A generic type with one member is judged by what it holds, `Wrap("a") * 2` is `MethodNotFound: Text.*`. `and`, `or` and `xor` combine two Booleans or two Numbers, `not` needs a Boolean, `is in` needs a list, Text, Range, Dictionary, enum or a type with an `in` method. `Sum`, `Average`, `Median` and `Normalized` need numbers, `Sum` also takes texts, Booleans and a type with its own `+`, `Average` one with its own `/` or one made of several numbers like `Spot(x, y)`, which gives a Spot of the averages. `Sorted`, `Order`, `SortedBy` and `Median` put each NaN behind all numbers (`Examples/Collections/SortedNumbers.strict`). `Mutable(1, 2)` is `TooManyArguments`.
- `and` and `or` of Booleans short-circuit: the right side runs only when the left side does not decide the result, on the VM, natively and in GPU kernels, so `list.Length > 0 and list(0) is 1` is safe on an empty list (`Boolean` and `Examples/LoopSpeed` `Rising` pin it). An Error check keeps its place too: `7 % number > 2 and Rest is not Error` runs the left side first and returns its Error (`Examples/ErrorOrder`). Only the check of a name the left side uses is asked first, so `found < 3 or found is Error` does not return the Error it checks for (`Examples/ErrorHandling` `IsSmallOrMissing`).
- Keywords (`from`, `to`, `is`, `in`, `and`, `or`, `not`, `constant`, `mutable`, ...) can't be names, `value` and `index` can't be declared in a method with a loop and no member is named `value` (it is the instance in every method). In a method that changes its object `value` stays the object as given: after `items(0) = amount` the member `items` is the changed one and `value.items` the one the method was called with (`Examples/Values` `Tally` pins it). A variable is declared once: a plain assignment, a `mutable` or a `constant` must not repeat a parameter (`VariableHidesParameterUseDifferentName`) or a variable of its own or an enclosing block (`NameAlreadyDeclared`), sibling blocks like `if` and `else` may each declare it. A parameter of a method is not named like a member or a constant of its type, and no parameter like `value`, or like `index` or `outer` in a method with a loop (`ParameterHidesMemberUseDifferentName`): a method has one name space, so `strict test` and `strict build` refuse it like `strict check` does, the member is never read in its place. A parameter of `from` may be named like a member (not like a constant), it is the value that member gets (`has numbers` with `from(numbers Numbers)`).
- The innermost name wins: a method, member or variable named like a type hides it (also right of `is`), `outer.Marker` is the type. A call that only fits the constructor still means the type: next to a method `List Text` or `List(term Term) Texts` the calls `List(Number)` and `List(Term)` make a list. A number in the call of an own list or text method reads its element: next to `Box Texts` the call `Box(1)` is the second text, also when a type Box exists. A constant of a member's type does not: with `has holder Holder` and `constant Wave` in Holder, a bare `Wave` stays the type Wave. Inside a loop `outer` is the value outside the loop, `outer.Marker` there is reported as ambiguous. A bare name in a loop body means the member of `value` when it has one, `Length` in a loop over numbers stays the own method: numbers have no `Length` of their own, only their `iterator` does.
- Members don't repeat their type when the name says it: `has number`, not `has number Number`.
- A member default is a literal, a constant, an empty `List(...)`/`Dictionary(...)` or a one-member type with literal arguments.
- Every argument can be named, in a constructor and in a method call, with and without a default: `Tell(1, count = 8, word = "b")` (`Examples/Shadowing/Crier.strict`). Arguments without a name stand first (`PositionalArgumentAfterNamed`), each one is given once (`ArgumentNamedTwice`), an unknown name is `MemberNotFound` or `ParameterNotFound`.
- A member of a type with a `Generic` member names that member's type: `has holder Holder(Size)`, not `has holder Holder` (`GenericMemberTypeMustBeNamed`).
- A type answers the methods of a member it is made of: its only member (`Text.Length` is its characters' `Length`) or a member named after its type (`has TextReader`). A call reaching any other member is written out, `function.method.Slots`, not `function.Slots` (`MemberMethodMustBeWritten`).
- Lead each method with a test. In tests, `is` compares two whole numbers strictly (`99999 is not 100000`) and allows `IsNearlyEqual` tolerance when either side has a fraction (`6.999999999999999 is 7`); in code, use `Number.IsNearlyEqual` (`(0.1 + 0.2).IsNearlyEqual(0.3)`), not on lists or texts (compare elements instead). A failed test prints the actual value as Strict code. See [Common mistakes](#common-mistakes) for test boundaries.
- Every value is used: a line in a method body that is not its last line must have no value (`ResultMustBeUsed` when it compiles), only `numbers.Add(5)` on a `mutable` list, a changing call and a call returning nothing are allowed. Any other result, also a Number like `numbers.Sum` or one that can be an Error, belongs in a condition, a comparison, an assignment, an argument, the result or a test line. A call returning nothing returns its Error to the caller, so it is not checked with `is Error` just to throw the result away.
- A method either reads and returns data or writes (create, delete, change, save, send, close, ...) and returns nothing, a failure is an Error: `Directory.Create(path)` (missing parent folders too), then `Directory.Exists(path)` to know more. A creating method may return the owning type or a handle type whose name ends in Handle. `strict check` reports any other result, including Boolean, Number and Text, on a writing method in a type with native methods as `WriteMustReturnNothing`. `Socket.Connect`, `Socket.Accept` and `Http.Start` are reads, one result for each connection.
- `File(path).ReadText` and `.ReadLines` of a missing file or a folder is `Error("FileNotFound: <path>")`, of a file that exists but can not be opened (held by another program for longer than about 50 ms, or without read rights) `Error("FileNotReadable: <path>")`, the path as given. An empty file reads as `""` (one empty line), `File(path).InMemory(text)` counts as existing. `Exists`, `Length`, `Modified` and `ReadBytes` give no Error (a missing file has no bytes).
- Inside a loop a bare method name is the own method of the type, else the element's (`for texts` then `Upper`). A name that is a method of both is refused by `strict check` (`LoopMethodMustBeUnambiguous`): write `value.Name` for the element or `outer.Name` for the instance. A method the element only gets from its member (`Key` of a Text's characters) never hides the own one. A method the type answers through its own member counts as its own (`Length` in a `for characters` of a type made of characters is the type's, not 1 for each character); when the element reaches it too, `strict check` refuses it the same way.
- An own type can not have the name of a base type like Text or File (`TypeNamesMustBeUnique`). A type name means the type of its own folder, else a base type, else the one inside the nearest folder above it (its subfolders included, up to the project root), else the one of the own project, a Strict package or a project next to it (a project without Strict next to it takes the projects next to the running Strict, which has to be on the same drive); two at the first place that has it are `AmbiguousType`. A type of a project next to it does not count for a name that is a method or list of an own member and is called like that: with `has Mill`, `Whirl(by)` and `Parts(1)` mean `Mill.Whirl(by)` and `Mill.Parts(1)`.
- Outside types that the short name cannot reach are written `package/folder/TypeName` only in declarations, method bodies use the plain type name; packages come from the README.
- `constant` for values computed from constants, a plain assignment (`total = input + 5`) for everything else that doesn't change, `mutable` only when a value really changes. A `mutable` variable has the type of its first value, a wider one is written behind its name: `mutable found Number or Text = count`, `mutable shape Shape = Circle(2)` with a trait or `mutable rows List(Number or Text) = (1, "a")` (`Examples/Evaluation/WiderVariable.strict`). Every later value has to fit the written type (`ReassignmentTypeMismatch`), after a new value of another type and in a loop that assigns one a variable of two types is tested again with `is` before it is used as one type. A written type that is the same as the type of the value or narrower is `RedundantTypeSpecification`. A constant that calls a method, joins lists or nests values that are not only numbers (`TypeInference(KnownTypes(...), NoShapes)`) is built once, a number, a text and a value made of numbers (`Complex(1, 0)`, `Size(Width(2), 3)`) are put where they are used; the default of an omitted constructor argument follows the same rule.
- An Error is handled where it shows up (returned, kept in a variable or checked with `is Error`), any other use returns it to the caller with one more stack trace line. A check of a call that cannot return Error, such as `PseudoRandom.Next`, is `ErrorCheckCannotFail`. `ignore(File(path).Delete)` calls and drops the result and any Error, the only way to drop an Error on purpose; the call must not change a mutable value (`IgnoredCallMustNotChange`), and `x is Error then a else a` is `ConditionalBranchesMustDiffer`. See `Examples/ErrorHandling.strict`.
- A result, member or parameter can have one of several types: `IsJobDone Boolean or Text`, `has input List(Number or Text)`, or `Dictionary(Text, Number or Text)`. `value is Number` on such a value is tested when it runs and `value` is a Number in its `then` or `if` branch, behind `and` and in its case line of `if value is`, and the type that is left in the `else`, behind `or` and after an `if` that returned (`Examples/Evaluation/EitherKind.strict`). Only a name is known this way, a member like `cell.Val` and a call like `Part` get a name first: `content = cell.Val`, else `Part` is called again. On one known type it is decided when compiling. Only the Any methods (`to Text`, `is`, ...) can be called on it (`Examples/Collections/ListFiltering.strict`), arithmetic, `<` and `>` on it are refused (`OperatorNeedsOneType`), `+` joins it to a Text or a list. `is` and `is in` compare it with either type, a Character and the Text of that one character are equal, also as elements of two plain lists, inside a pair or a nested list it is an `ArgumentTypeMismatch`. Natively an or-type holds one of Number, Boolean, Character or Byte and one type whose values are references (Text, lists, records), in one 8 byte word: the test asks whether the word is a reference. Two values (`Number or Character`), two references (`Texts or Text`) and `or Error` are refused (`OrTypeMustMixValueAndReference`). A type with one member counts as what it holds: with `has amount Number` in Radius `Radius or Text` is allowed and `Radius or Number` is refused.
- A list holds one type. `("a", 2)` is a pair for a Dictionary, read with `.Key` and `.Value`, its `(0)`, `.First` and `.Last` are a `ListMustHaveOneType`. A list of three or more values that mixes numbers and texts, like `("a", 2, "b")`, is a `List(Number or Text)`, numbers and one type with members give a `List(Number or Shape)`, a row whose values a built program can not tell apart (`(true, 1, 2)`, `("a", shape, 1)`, two types without a common trait) is a `ListMustHaveOneType`. Rows of different length or order in one list, `((1, "a", 2), (3, "c"))`, are each a `List(Number or Text)`, also when a pair is added to longer rows (`Examples/Evaluation/AppendedRows.strict`). Values of one type that hold different types for a trait, `(Holder("a", Alpha(5)), Holder("b", Beta(5)))`, are a list of `Holder` (`Examples/Traits/Booth.strict`). A `mutable` variable that gets such a value with another type later is written with its type: `mutable slip Slip = Slip("a", Parcel(3))` (`Examples/Traits/Weighing.strict`). Such a list only fits its own type: for `Numbers` or `Texts` it is an `ArgumentTypeMismatch`, `ReassignmentTypeMismatch` or `ReturnTypeMismatch`. The keys and values of a `Dictionary(Text, Number)` are checked the same way: in `Add`, `set`, `get`, `Remove` and `kinds(key)`, and when a whole dictionary is passed, assigned or returned.
- `List(...)` takes the type of its elements and makes an empty list, `List(Text)` or `List(Mutable(Number))`. A list of values is written `(one)` or `(one, two)`: `List(one)` and `Numbers(one)` are a `ListNeedsElementType`.
- `text to Number` (`Number("5")` is `ArgumentTypeMismatch`, `Number(...)` takes a number and `Boolean(...)` a Boolean) needs the whole text to be a decimal number, `"-17"`, `".5"` or `"1e10"`, blanks may stand in front. What `to Text` writes is read back, also `"Infinity"` and `"NaN"`, and `"1e999"` is Infinity: check a number from outside with `<` and `>` before using it. Everything else is `Error("InvalidNumber: ...")`, the same on every system: `"0x10"`, `"nan(0x10)"`, a blank behind the number or text after a zero character.
- `Process.IsTesting` is true while `strict test`, `strict check` or the tests of a build run, in the interpreter and in a native test program, and false in every started program, also with `strict run` (`Examples/Evaluation/WhileTesting.strict`): code that writes user files or opens a window can stop there. `Process.IsInterpreted` is true while the interpreter runs the code, in `strict run` and the first pass of `strict test`, and false in every build. `Process.Edits` counts how often `STRICT_RUN=steps strict run` took a changed source into the running program, 0 everywhere else: code that keeps a finished picture or list makes it again when the number changes.
- Converting a list with `to Numbers` converts each element and returns the first `Error`: `("1", "nope", "3") to Numbers` is `Error("InvalidNumber: nope")`. A single value is not converted to a list: `"12" to Numbers` is an `ArgumentTypeMismatch`, write `"1,2".Split(",") to Numbers`. `value to Type` needs a `to Type` method of the value: `5 to Meters` and `"true" to Boolean` are a `MethodNotFound`, write `Meters(5)` and `text is "true"`. The same holds for every element of a list and for a type with several members: `(plain, plain) to Numbers`, `rows to Numbers`, `numbers to Number` and `plain to Number` are a `MethodNotFound`, a type with one member converts like it (`Label("1") to Number`).
- A call of a method returning `Mutable(...)` as a statement (`numbers.Add(5)`) changes the `mutable` variable it is called on.
- A method assigning a `mutable` member changes the instance it is called on, which has to be a `mutable` variable or member: `mutable ticker = Ticker(0)`, then `ticker.Next` twice gives 1 and 2 (`ChangingCallNeedsMutableVariable` otherwise). When the method ends with an Error, returned or passed on from a call, the instance keeps the changes made until then (`Examples/Handing/KeptChange`). A change of an element or of a member of a variable (`rows(0).Add(5)`, `holder.ticker.Next`) would be lost and is reported the same way: assign the changed element or call it in a method of the owning type.
- A parameter whose type has changing methods is a reference: `ColorValue(random)` with `mutable random = PseudoRandom(7)` advances `random` itself (its `from(random PseudoRandom)` calls `random.Get(0, 1)` three times), a value that is no mutable variable is passed as a copy.
- A mutable object is not passed (as receiver or argument, itself, as a member list, in a list, or through a call that gives it back) in a call, operator or list in which another argument changes it: `Show(tal, tal.Note(5))` and `tal.Show(tal.Note(5))` are `ArgumentMustNotBeChangedInItsCall`, also when the change happens in a method it is handed to. Call `noted = tal.Note(5)` first, or keep `copy = tal` to pass it as it was. Numbers, texts and other values without changing methods may be read next to a change (`tal.note + tal.Note(5)`, left to right), so may two different objects. A call counts as a change only when its method is proven to change: it assigns a `mutable` member or an element of one, adds to one in a statement, or calls a method proven to do so on a member, itself or by handing it on, of any depth; reading (`queue.Length`) is none. A variable handed to a parameter counts the same way (the method changes that parameter). What can not be known counts as a change: a trait method it is handed to, a member of an unknown type. An object of an unknown type counts as passed.
- A changing method called on a value of a trait type (a variable, member, parameter, list element or result) would change nothing and is `ChangingCallNeedsConcreteType`: declare the type that implements the trait, or let the method return a new instance. A trait method counts as changing when one of the known types implementing the trait is proven to change in it, a method no type changes in is a reading one and allowed. A method that stands for a method of a trait takes what the trait's method is given and returns what that one returns, else it is `TraitMethodMismatch`: `Grow(by Text)` for `Grow(by Number)`. A type with one member stands for what it holds, further parameters need a default.
- Values of a trait type are equal when they have the same type and all their members are equal, the same as everywhere else: in `is`, `is in`, `Index`, `Count`, `Unique` and as the key of a Dictionary (`Examples/Traits/VaultSearch.strict`). A value of a trait type can not be asked for its type, `shape is Square` is `TraitTypeCannotBeTested`: give the trait a method each type answers, or use an or-type. Comparing it with a value is fine: `shape is Square(2)`.
- A type name is its default instance (members with their defaults), a new one every time: `Bag.Count` called from another type calls Count on a new `Bag`, `Ticker.Next` gives 1 each time (keep a `mutable ticker = Ticker` to continue), constants and methods using no members need no instance. A member without a default that is left out in front of a named argument (`Part(mask = 3)`) takes the caller's variable, parameter or member of the same name, never a member of the caller's members, and stays unset without one. A bare type name leaves such members unset, an unset text reads as `""`, a number as 0. A test reading a member without a default directly, or calling a method bare that reads such an instance member anywhere in its body (also inside `if`, `then`/`else` and `and`/`or`), has no instance and is `MemberNeedsInstance`: call it on an instance. Calling a method that reads members on the name of another type is `MemberNeedsInstance` as well when not all members of that type have a default (`Port.Spent(day)` with `has model Text`): call it on an instance, `Logger.Log` is the console logger and needs none. A member of an instance type without a default that stays unset (`Unchained("a")` leaves its `next`) is `Error("MemberNeedsInstance")` when it is read through, passed, stored or returned, on the VM and natively (`Examples/Values/Unchained`). One exception: a member whose type is one number, a few bytes or two or more numbers of 32 bits (an angle, a colour, a size, `Math/Vector3`) reads 0 in a built program when it stays unset, there is no room for the error in these values and a check at every read would slow every loop. `strict check` runs on the VM and shows the error. `logger` is the console `Logger` in every method. A different logger is passed into `from`, and you can define that logger yourself.
- A custom `from` keeps the constructor of the members when their counts differ: `ColorValue(random)` and `ColorValue(0.5, 0, 0)`.
- Values never change: `list + element` gives a new list. The runtime reuses the old memory in place since the old version is not used anymore (using it again forces a copy, that is bad code). `numbers.Add(5)` and `numbers.Remove(5)` change a `mutable` variable only as a statement of their own, inside of an expression, `numbers.Add(5).Length`, they give a new list and leave the variable alone (`Examples/Collections/AddedCopies.strict`).

## Common mistakes

- A method whose only line is a test has no tests. That line is the body.
- `strict test <file> unit` skips the tests of `slow` methods without a word. A new test in a slow method is unproven until `strict test <file> <Method>` (VM) or the native folder test ran it.
- The test section ends at the first non-boolean expression, including `name = expression`. A `constant` between tests still counts as a test. Two `constant` lines in a row end the tests. Later lines run as the body.
- `and` and `or` of Booleans short-circuit (`Language.md`), also natively and in GPU kernels. Separate lines do not: an assignment before an `if` runs for every iteration, put costly work inside the branch that needs it.
- An Error passed as an argument or put into a list returns from the caller, also the `ModuloByZero` of a remainder: `(7 % count).Minimum(2)` or `(1, 7 % count).Sum` with a `count` of 0 (`Examples/Evaluation/HandedRemainders`). A loop that runs on the GPU does not look for it. A test keeps it in a local (`name = expression`) and checks `is Error` before `.Name`.
- A method named `Run` makes the file a program (`Name.exe`, no test executable).
- Tests inside `Dictionary.strict` run the Strict methods, not the runtime natives. Test the natives from a type that uses a `Dictionary`.
- A type already at the method limit gets a new small type. Do not grow `TypeInference`, `KnownTypes`, `ResolveCheck`, `FileCheck`, `TypeShape`, `Machine` or `Frame`.
- `(x)` around one value is a one-element list.
- A loop that belongs on the GPU and falls back to the CPU is a fatal Error. No compatible GPU is one log line, then the CPU.
- Do not add a file over about 1 MB. Fixtures stay tiny. Application data lives in its own repo. A README says what a package is and how to use it.
- Mutation stays off IO and off anything that loads a model. Put that logic in a helper with small literal inputs. Get approval from the owner or coordinator before tests over a few minutes.
- Do not pipe `strict build` or `strict test` through a command that hides the exit code.

## Examples (from Number.strict, Text.strict and List.strict)
```
	3 + 4 is 7
	2 is not 3
	5 to Text is "5"
	2.4.Floor is 2
	"Hey" + " " + "you" is "Hey you"
	"Your age is " + 18 is "Your age is 18"
	"5" to Number is 5
	"lo" is in "hello there"
	"hello".StartsWith("hel")
	(1, 2) to Text is "(1, 2)"
	(1, 2, 3) + (4, 5) is (1, 2, 3, 4, 5)
	("1", "2") to Numbers + (3, 4) is (1, 2, 3, 4)
	(1, 2, 3) - 3 is (1, 2)
	(2, 4, 6) / 2 is (1, 2, 3)
	(1, 2) * (3, 5) is (3, 10)
	(1, 2, 3).Sum is 6
	3 is in (1, 2, 3)
	(1, 2, 3).Index(9) is -1
	("Hi", "Hello", "Hi").Count("Hi") is 2
```
A position below zero counts from the end, its fraction is cut after the length is added: `(1, 2, 3, 4, 5)(-1.5)` reads the place 3.5 and gives 4. A negative start of `Substring` and `Slice` counts from the end (`"abcd".Substring(-2, 2) is "cd"`, `(1, 2, 3).Slice(-1, 1) is (3)`), a range that does not fit into the text or list is an Error (`SubstringOutOfRange`, `SliceOutOfRange`, a `Slice` of 0 elements is always the empty list), on the VM and natively.

## Members, variables, constants
Members are defined at the top of a type file, before the first method (`MembersMustComeBeforeMethods`). A type is composed of its members and can be passed as any of them (the other way round only a type with one member takes its value directly, a Number, a list or a Boolean for a type with several members is refused with `ArgumentTypeMismatch` or `ReturnTypeMismatch`: write `Holder(value)`; the same holds for list elements, dictionary values and each type of `Number or Text`, a value of an enum is a number, a type without members and constants is none; a value becomes one of the type of its place, the same for arguments, members, results, list elements, dictionary keys and values and assignments: a type with several members gives the member of the wanted type, in a Text its text like `(n, 4)`, a Number in a Character is the character with this code), but an operator the type does not have is not taken from a member when the type has several: arithmetic or a comparison with a Number or with the same type is refused (`OperatorNeedsOneMember`: read a member or call a method like `Rod(prices, length).Result`, a type with one member is that member; `Sorted`, `Order`, `Minimum` and `Maximum` of a list with such elements are refused too, sort by numbers or texts with `cards.SortedBy(ranks)` or give the type its own `<`; a Number member lends only Number's own methods, its iterator lends nothing, so a Character has no Length), if a member type is a trait (methods without implementation) the type implements its methods: `has Shape`, spelled like the type. `has shape` or `has inner Shape` is a value the type holds, also beside `has Shape` (`Examples/Traits/Shell`). A type that defines `<` (List and Text do) gets `>`, `<=` and `>=` from it: `a > b` is `b < a`, `a >= b` is `not a < b`, so `((3, 1), (3, 9)).Maximum is (3, 9)`. Members are `has` (the default), `constant` (precomputed, anything built only from constants is a constant too) or `mutable` (rare, only for optimizations). A member or parameter can have a default like `has activation = Activation.Sigmoid`. A copy with some members replaced names them: `Unit(unit, health = unit.health - damage)`, a positional argument after the copied instance is `CopyChangesMustBeNamed`.

Inside a type the members and methods of a member are called by their short name: with `mutable Hopper` in Garden, `Wheel` is `Hopper.Wheel` and `Whirl(by)` is `Hopper.Whirl(by)`. A variable, own method, own constant or type of that name comes first. A short call to a changing method changes Garden too, so `garden.Work(3)` keeps it (`Examples/Shadowing/Garden.strict`). The member is only changed by its own methods, called in a method of Garden: `garden.Whirl(3)` from outside is refused with `ChangingCallNeedsMutableVariable`, `Wheel = by` in Garden with `AssignmentNeedsMutableVariable`.

A member of type `Generic` makes a type generic, one type argument per `Generic` member: `Couple("a", 2)` with `has first Generic` and `has second Generic` is a `Couple(Text, Number)`. Methods are compiled per instance, so a call on a `Generic` member reaches the concrete type (`Examples/Algorithms/Couple.strict`, `Examples/Collections/Boxed.strict`). A `Generic` inside another member type, `has items List(Generic)`, is no type argument and gets no value (`TooManyArguments`): `has items Generic` holds a list as well.

Any is the basis of every type and gives each one `from`, `to Type`, `to Text`, `to HashCode`, `is(other)` and `Members`. An options type (members with defaults) gets `Parsed(arguments)` and `Usage` generated: `MossOptions.Parsed(arguments)` reads `--json_output` for `jsonOutput`, numbers, texts, repeated `Texts`, flags and the constant names of an enum member in lower case (`CommandLine.strict`), `Usage` lists every option with its default and the `Help` constant. Some base types are tiny:
```
has number
from(text)
	Character("b") is "b"
	Character(9) is Tab
	Character("ab") is Error
	text.Length is 1 then text(0) else Error
```
A Text is a list of characters (`has characters`): `Length`, `text(index)`, `Substring`, `IndexOf` and a `for` over it count characters (code points, `Character(8364) to Text` is one character of three bytes), `Bytes` gives its UTF-8 bytes and `Text.Utf8(bytes)` the text of such bytes (kept as they are: bytes that are no UTF-8, cut short, longer than needed like `(192, 175)` for a slash, a surrogate or above 1114111, are one character with the code of their first byte, 128 or more, never an ASCII character); a Name is a Text with constraints (`has text with Length > 1 and " " is not in value`). A type with one member is that member: `Byte(5)` prints as `5`, calling it with a value of that member wraps the value unless the type has its own `from` taking it: `Float8(0.3)` is `0.3125` (E4M3: the nearest value, ties to even, at most 448, the same on the Strict VM, the CPU and the GPU). A calculated Number that goes into a type of fewer bits (a Byte: `has number with value.Bits is 8`) loses its fraction and keeps the lower bits, nothing is limited or checked: 300.5 is 44, -3.5 is 253, 12.75 is 12, NaN and Infinity are 0. This holds for a result, argument, member, list element and dictionary value and for `number to Byte`, in the interpreter, on the CPU and on the GPU (`Examples/Evaluation/LowBytes.strict`). Arithmetic with a Byte is Number arithmetic, `level + 100` can be more than 255 until it goes into a Byte again. Writing `Byte(300.5)` checks the value and is a `ConstraintNotMet`, use `Clamp(0, Byte.Max)` where a value has to stop at the ends.

Variables live in a method body: `constant` for constant values, a plain assignment (`fraction = value % 1`) for anything else that does not change, `mutable` only when it has to change:
```
TrimStart Text
	mutable startIndex = 0
	for characters
		if value is " "
			startIndex = startIndex + 1
		else
			return Substring(startIndex, characters.Length - startIndex)
	""
```

A computed name is one expression evaluated again on every use, only for very simple things (`Examples/ComputedRectangle.strict`), one no later line uses is `UnusedComputedNameMustBeRemoved` (often a misspelled assignment):
```
	mutable position = 3
	next(add = 1) = position + add
	next is 4
	next(2) is 5
```

## if expressions
`if` comes in block, single-line and selector form, all of them are expressions:
```
if value > 0
	value
```
```
value > 0 then value else 0
```
An `else` belongs to the nearest `then` before it that has none, `a then b then c else d else e` is `a then (b then c else d) else e` (`Examples/Evaluation/NestedChoice.strict`).
The selector works like switch or match elsewhere, without an `else` a value no case matches is an Error at runtime:
```
if operation is
	"add" then value
	"subtract" then 0 - value
	"multiply" then value * value
```

## for
`for` is the only loop. It iterates anything that implements Iterator (List, Number, Range, Enum, Dictionary, ...). `value` is the current element, `index` its position and `outer` the value outside the loop. Loops whose body only calculates run in parallel on the CPU cores or on the GPU automatically.
```
	for (1, 2, 3)
		logger.Log(index + ": " + value)
```
Numbers have 64 bits, and a loop over a list of them computes with 64 bits, one element after the other, on the VM and natively. A simple numeric loop becomes a vector loop when its list is declared with 32 bit numbers: `Float32s`, `numbers Numbers with value.Bits is 32`, or for a list of instances the number members constrained that way. `strict check` names the loops that could be one, as a speed hint after its issues: `Oracle.strict:line 6: Hint: Result loops over 64 bit numbers (numbers) one by one, a vector loop needs Float32s or value.Bits is 32`. A hint is no issue: it does not change the exit code and nothing refuses the loop (the hints of a folder are kept in `obj/Strict.hints` until one of its binaries is newer). Floating-point loops reassociate and contract operations (`fastmath`) for SIMD and GPU speed, so last digits may differ between machines; add `exact` at the end of a method header (e.g. `Step Number exact`) to opt out for lockstep code.
A single iterator is always `value`, two or more are named in one `for` instead of nesting loops: `for y, x in Height, Width` runs the loop of x for every y, `outer` and `outer.index` in its body are the value and index outside the whole `for` (each iterator can use the names before it: `for type, method in types, type.methods`), `for width, height in sizes` names the parts of each element. Two counts that are numbers (`for y, x in height, width`) run as one loop over `height * width` elements when the loop collects a list and its body only calculates, so it runs in parallel like any other calculating loop (counts are cut to whole numbers, a negative count is 0); a nest that sums, or whose body calls something, stays a nest.
```
	for y, x in Range(-Radius, Radius + 1), Range(-Radius, Radius + 1)
		if bitmap.IsInside(pixel, x, y)
			bitmap.Colors(pixel + x + y * bitmap.Size.Width)
```
`for 10` counts from 0 to 9, `for Range(2, 5)` gives 2, 3 and 4 (a bound, count or index with a fraction is cut to its whole number, `for Range(0.5, 3.5)` gives 0, 1 and 2), iterating an enum (a type of only constants) gives its constants. Beside an own method Tone, `for Tone` gives the constants only when the file names one of them (`Tone.Dark`), else it calls the method, as `for Tone(2)` and `for other.Tone` do. A value of an enum, the parameter `tone Tone` or `value` in `for Tone`, has the type of the enum and none of the operators and methods of Text or Number: write `value to Text + "!"` or `Number(level) + 1`. The constant itself is used directly, `Tone.Dark + "!"`. `for as long as condition` repeats while the condition holds:
```
GCD Number
	GcdCalculator(48, 18).GCD is 6
	mutable current = first
	mutable modulo = second
	for as long as modulo is not 0
		remainder = current % modulo
		current = modulo
		modulo = remainder
	current
```

## Dictionaries
A Dictionary is a list of key and value pairs, `value.Key` and `value.Value` read them in a `for`, its list methods work on these pairs (`prices.First.Key`, `prices.Slice(0, 2)`). `prices("Apple")` reads a value (a missing key is the `KeyNotFound` Error), `prices("Apple") = 4` on a `mutable` dictionary sets it:
```
mutable counts = Dictionary(Text, Number)
for words
	counts(value) = (value is in counts then counts(value) else 0) + 1
```
There are no other collections: List and Dictionary pick their internal representation at runtime from how they are used.
Each pair stands in its own brackets, `Dictionary(("p", 5))`, `Dictionary("p", 5)` is `DictionaryNeedsPairs`. Keys compare like `is`: `-1 * 0` is the same key as `0`, and `0 / 0` is never found. Written keys or values may mix a number and a text: `Dictionary((3, 1), ("3", 4))` is a `Dictionary(Number or Text, Number)`. A Dictionary is an `Iterator` of its pairs, `is` and `HashCode` follow their order.

## for as a value
The last line of a method is its result and a `for` is an expression: the values of its body are collected into a list (a nested `for` adds to the same list, so the rows of a `List(Numbers)` come from a method of their own), which becomes a Text, a Number or a Boolean when the method returns one. Every path gives a value of the declared type: an `if` without `else` or an assignment at the end (`MethodMustHaveAResult`), another type in a `return`, a branch or a `for` (`ReturnTypeMismatch`) and another type given to a mutable (`ReassignmentTypeMismatch`) do not compile.
```
in(key Generic) Boolean
	2 is in Dictionary((1, 1), (2, 2))
	for keysAndValues
		value.Key is key
```
Filter, map and reduce like a pipe in functional languages (the even numbers up to 9 times 10, summed), in C# `Enumerable.Range(0, 10).Where(n => n % 2 == 0).Select(n => n * 10).Sum()`:
```
for Range(0, 10)
	if value % 2 is 0
		value * 10
```
More in `Examples/RemoveParentheses.strict` and the other examples.

