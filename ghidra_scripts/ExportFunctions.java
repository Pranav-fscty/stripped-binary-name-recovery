// Export every function of the current (stripped) program as JSON.
// Usage: analyzeHeadless ... -postScript ExportFunctions.java <out.json> [decompile_timeout_s]
// Output: {"image_base": "...", "functions": [{address, name, is_thunk, is_external, section,
//           pseudocode, imports, strings}]}
//@category NameRecovery

import java.io.FileWriter;
import java.io.Writer;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.symbol.Reference;

public class ExportFunctions extends GhidraScript {

    static Set<String> calledImports(Function f, ghidra.util.task.TaskMonitor monitor) {
        Set<String> out = new TreeSet<>();
        for (Function callee : f.getCalledFunctions(monitor)) {
            Function target = callee.isThunk() ? callee.getThunkedFunction(true) : callee;
            if (target != null && target.isExternal()) {
                out.add(target.getName());
            }
        }
        return out;
    }

    static List<String> stringLiterals(ghidra.program.model.listing.Program program, Function f) {
        Set<String> out = new LinkedHashSet<>();
        InstructionIterator it = program.getListing().getInstructions(f.getBody(), true);
        while (it.hasNext()) {
            Instruction ins = it.next();
            for (Reference ref : ins.getReferencesFrom()) {
                Address to = ref.getToAddress();
                if (to == null || !to.isMemoryAddress()) {
                    continue;
                }
                Data data = program.getListing().getDataAt(to);
                if (data != null && data.hasStringValue()) {
                    Object v = data.getValue();
                    if (v != null) {
                        String s = v.toString();
                        if (s.length() > 400) {
                            s = s.substring(0, 400);
                        }
                        out.add(s);
                    }
                }
            }
        }
        return new ArrayList<>(out);
    }

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        String outPath = args[0];
        int timeout = args.length > 1 ? Integer.parseInt(args[1]) : 120;

        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        JsonArray functions = new JsonArray();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            JsonObject o = new JsonObject();
            Address entry = f.getEntryPoint();
            o.addProperty("address", Long.toHexString(entry.getOffset()));
            o.addProperty("name", f.getName());
            o.addProperty("is_thunk", f.isThunk());
            o.addProperty("is_external", f.isExternal());
            MemoryBlock block = currentProgram.getMemory().getBlock(entry);
            o.addProperty("section", block == null ? "" : block.getName());

            String code = "";
            if (!f.isExternal()) {
                DecompileResults res = decomp.decompileFunction(f, timeout, monitor);
                if (res != null && res.decompileCompleted() && res.getDecompiledFunction() != null) {
                    code = res.getDecompiledFunction().getC();
                }
            }
            o.addProperty("pseudocode", code);

            JsonArray imports = new JsonArray();
            for (String s : calledImports(f, monitor)) {
                imports.add(s);
            }
            o.add("imports", imports);

            JsonArray strings = new JsonArray();
            for (String s : stringLiterals(currentProgram, f)) {
                strings.add(s);
            }
            o.add("strings", strings);
            functions.add(o);
        }

        JsonObject root = new JsonObject();
        root.addProperty("image_base", Long.toHexString(currentProgram.getImageBase().getOffset()));
        root.addProperty("program", currentProgram.getName());
        root.addProperty("ghidra_version", ghidra.framework.Application.getApplicationVersion());
        root.add("functions", functions);

        Gson gson = new GsonBuilder().disableHtmlEscaping().create();
        try (Writer w = new FileWriter(outPath)) {
            gson.toJson(root, w);
        }
        println("ExportFunctions: wrote " + functions.size() + " functions to " + outPath);
    }
}
