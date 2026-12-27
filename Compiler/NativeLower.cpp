// Lowers one host part in process: what mlir-opt (MlirSplit.Passes), mlir-translate --mlir-to-llvmir and
// clang -c -x ir -O3 do for it. Built once per machine into Tools/StrictLower by Lowering.strict, called through Library.
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

static const char* const MsvcTriple = "x86_64-pc-windows-msvc";

// strict.h is C only: a Text argument is the address in the low 48 bits of its double, a Text result its address.
static const char* Text(double value)
{
	uint64_t bits;
	memcpy(&bits, &value, sizeof bits);
	return (const char*)(uintptr_t)(bits & 0xFFFFFFFFFFFFull);
}

static double Result(const char* text)
{
	uint64_t bits = (uint64_t)(uintptr_t)text;
	double value;
	memcpy(&value, &bits, sizeof value);
	return value;
}

// The LLVM IR text of the part after the six passes, as mlir-translate prints it, or the diagnostics in problem.
static bool Translate(const std::string& mlirPath, std::string& text, std::string& problem)
{
	llvm::raw_string_ostream problems(problem);
	auto file = llvm::MemoryBuffer::getFile(mlirPath);
	if (!file)
	{
		problem = "cannot read " + mlirPath + ": " + file.getError().message();
		return false;
	}
	auto sources = std::make_shared<llvm::SourceMgr>();
	sources->AddNewSourceBuffer(std::move(*file), llvm::SMLoc());
	mlir::MLIRContext context(mlir::MLIRContext::Threading::DISABLED);
	context.loadDialect<mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::cf::ControlFlowDialect,
		mlir::scf::SCFDialect, mlir::LLVM::LLVMDialect>();
	mlir::registerBuiltinDialectTranslation(context);
	mlir::registerLLVMDialectTranslation(context);
	mlir::SourceMgrDiagnosticHandler reporting(*sources, &context, problems);
	mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceFile<mlir::ModuleOp>(sources, &context);
	if (!module)
		return false;
	mlir::PassManager passes(&context, mlir::ModuleOp::getOperationName(), mlir::PassManager::Nesting::Implicit);
	passes.addPass(mlir::createSymbolDCEPass());
	passes.addPass(mlir::createSCFToControlFlowPass());
	passes.addPass(mlir::createArithToLLVMConversionPass());
	passes.addPass(mlir::createConvertFuncToLLVMPass());
	passes.addPass(mlir::createConvertControlFlowToLLVMPass());
	passes.addPass(mlir::createReconcileUnrealizedCastsPass());
	if (mlir::failed(passes.run(*module)))
		return false;
	// mlir-translate reads the text mlir-opt wrote: the order of block uses (phi inputs) is the one of a parsed module
	std::string lowered;
	llvm::raw_string_ostream printing(lowered);
	module->print(printing);
	module = mlir::parseSourceString<mlir::ModuleOp>(lowered, &context);
	if (!module)
		return false;
	llvm::LLVMContext translating;
	std::unique_ptr<llvm::Module> translated = mlir::translateModuleToLLVMIR(*module, translating);
	if (!translated)
		return false;
	translated->removeDebugIntrinsicDeclarations();
	llvm::raw_string_ostream printed(text);
	translated->print(printed, nullptr);
	return true;
}

// The object of the LLVM IR text for cpu (native is this machine with its features) and target, like clang -c -x ir does
// with -O3 or, if it is plain, with -O0.
static bool Compile(const std::string& irPath, const std::string& text, const std::string& cpu, const char* tripleName,
	bool isPlain, std::string& problem)
{
	static std::once_flag initialized;
	std::call_once(initialized, []
	{
		LLVMInitializeX86TargetInfo();
		LLVMInitializeX86Target();
		LLVMInitializeX86TargetMC();
		LLVMInitializeX86AsmPrinter();
		LLVMInitializeX86AsmParser();
	});
	llvm::LLVMContext context;
	llvm::SMDiagnostic diagnostic;
	std::unique_ptr<llvm::Module> module = llvm::parseIR(llvm::MemoryBufferRef(text, irPath), diagnostic, context);
	if (!module)
	{
		llvm::raw_string_ostream problems(problem);
		diagnostic.print(irPath.c_str(), problems);
		return false;
	}
	llvm::Triple triple(tripleName);
	std::string failure;
	const llvm::Target* target = llvm::TargetRegistry::lookupTarget(triple, failure);
	if (!target)
	{
		problem = failure;
		return false;
	}
	llvm::SubtargetFeatures features;
	if (cpu == "native")
		for (const auto& feature : llvm::sys::getHostCPUFeatures())
			features.AddFeature(feature.getKey(), feature.getValue());
	llvm::TargetOptions options;
	options.EmitAddrsig = true;
	std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(triple,
		cpu == "native" ? llvm::sys::getHostCPUName() : llvm::StringRef(cpu), features.getString(), options, std::nullopt,
		std::nullopt, isPlain ? llvm::CodeGenOptLevel::None : llvm::CodeGenOptLevel::Aggressive));
	module->setTargetTriple(triple);
	module->setDataLayout(machine->createDataLayout());
	llvm::PipelineTuningOptions tuning;
	tuning.LoopUnrolling = true;
	tuning.LoopInterleaving = true;
	tuning.LoopVectorization = true;
	tuning.SLPVectorization = true;
	llvm::PassBuilder builder(machine.get(), tuning);
	llvm::LoopAnalysisManager loops;
	llvm::FunctionAnalysisManager functions;
	llvm::CGSCCAnalysisManager graphs;
	llvm::ModuleAnalysisManager modules;
	llvm::TargetLibraryInfoImpl library(triple);
	functions.registerPass([&] { return llvm::TargetLibraryAnalysis(library); });
	builder.registerModuleAnalyses(modules);
	builder.registerCGSCCAnalyses(graphs);
	builder.registerFunctionAnalyses(functions);
	builder.registerLoopAnalyses(loops);
	builder.crossRegisterProxies(loops, functions, graphs, modules);
	if (isPlain)
		builder.buildO0DefaultPipeline(llvm::OptimizationLevel::O0).run(*module, modules);
	else
		builder.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3).run(*module, modules);
	std::error_code unopened;
	llvm::raw_fd_ostream object(irPath + ".o", unopened, llvm::sys::fs::OF_None);
	if (unopened)
	{
		problem = "cannot write " + irPath + ".o: " + unopened.message();
		return false;
	}
	llvm::legacy::PassManager emitting;
	emitting.add(llvm::createTargetTransformInfoWrapperPass(machine->getTargetIRAnalysis()));
	emitting.add(new llvm::TargetLibraryInfoWrapperPass(library));
	if (machine->addPassesToEmitFile(emitting, object, nullptr, llvm::CodeGenFileType::ObjectFile))
	{
		problem = "no object file for " + triple.str();
		return false;
	}
	emitting.run(*module);
	return true;
}

extern "C"
{
	// Lowers part index of base (base-index.mlir): writes its LLVM IR to base-index and its object to base-index.o,
	// "" or what failed. A plain part is not optimized. The texts are only read during the call.
	__declspec(dllexport) double strict_lower_level(double base, double index, double cpu, double target, double isPlain)
	{
		static thread_local std::string problem;
		problem.clear();
		std::string part = std::string(Text(base)) + "-" + std::to_string((long long)index);
		std::string text;
		if (!Translate(part + ".mlir", text, problem))
			problem = "lowering " + part + ".mlir failed: " + problem;
		else
		{
			std::error_code unopened;
			llvm::raw_fd_ostream written(part, unopened, llvm::sys::fs::OF_None);
			if (unopened)
				problem = "cannot write " + part + ": " + unopened.message();
			else
			{
				written << text;
				written.close();
				std::string failed;
				if (!Compile(part, text, Text(cpu), Text(target), isPlain != 0, failed))
					problem = "compiling " + part + " failed: " + failed;
			}
		}
		return Result(problem.c_str());
	}

	// The call of compilers built before strict_lower_level, they optimized every part.
	__declspec(dllexport) double strict_lower_target(double base, double index, double cpu, double target)
	{
		return strict_lower_level(base, index, cpu, target, 0);
	}

	// The call of compilers built before strict_lower_target, they only lowered for MSVC.
	__declspec(dllexport) double strict_lower_part(double base, double index, double cpu)
	{
		return strict_lower_target(base, index, cpu, Result(MsvcTriple));
	}
}
