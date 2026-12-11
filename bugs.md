# Bugs
- `strict check NeuralNetworks/MachineUse.strict` reports 6 issues since 4f6cc5d8 (lines 15, 84 and 86 too long, `1.5` in line 120 unnamed, outer brackets in line 154, parameter `minimumVram` of `Models` hides the member), so `strict test NeuralNetworks/MachineUse.strict unit` exits 1 although its tests pass
