// Rename every FUN_* function using the name-recovery server.
// Works in the Ghidra GUI (Script Manager) and headless:
//   analyzeHeadless ... -postScript RenameFunctions.java <server_url> <threshold> [report.json]
// A function is renamed only if the server's confidence (mean token log-prob) is >= threshold.
// The original FUN_* name is kept in a plate comment.
//@category NameRecovery
//@menupath Tools.Name Recovery.Rename FUN_ functions

import java.io.FileWriter;
import java.io.Writer;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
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
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.SourceType;

public class RenameFunctions extends GhidraScript {

    private Set<String> calledImports(Function f) {
        Set<String> out = new TreeSet<>();
        for (Function callee : f.getCalledFunctions(monitor)) {
            Function target = callee.isThunk() ? callee.getThunkedFunction(true) : callee;
            if (target != null && target.isExternal()) {
                out.add(target.getName());
            }
        }
        return out;
    }

    private List<String> stringLiterals(Function f) {
        Set<String> out = new LinkedHashSet<>();
        InstructionIterator it = currentProgram.getListing().getInstructions(f.getBody(), true);
        while (it.hasNext()) {
            Instruction ins = it.next();
            for (Reference ref : ins.getReferencesFrom()) {
                Address to = ref.getToAddress();
                if (to == null || !to.isMemoryAddress()) {
                    continue;
                }
                Data data = currentProgram.getListing().getDataAt(to);
                if (data != null && data.hasStringValue() && data.getValue() != null) {
                    String s = data.getValue().toString();
                    out.add(s.length() > 400 ? s.substring(0, 400) : s);
                }
            }
        }
        return new ArrayList<>(out);
    }

    @Override
    public void run() throws Exception {
        String[] args = getScriptArgs();
        String url = args.length > 0 ? args[0] : askString("Name recovery", "Server URL", "http://127.0.0.1:8000");
        // Default: tuned on val for the default model on the llama.cpp backend (results/agent-b/rename_threshold_large_full.json).
        double threshold = args.length > 1 ? Double.parseDouble(args[1]) : -0.778;
        String reportPath = args.length > 2 ? args[2] : null;

        Gson gson = new GsonBuilder().disableHtmlEscaping().create();
        HttpClient client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(Duration.ofSeconds(10)).build();
        DecompInterface decomp = new DecompInterface();
        decomp.openProgram(currentProgram);

        List<Function> todo = new ArrayList<>();
        FunctionIterator it = currentProgram.getFunctionManager().getFunctions(true);
        while (it.hasNext()) {
            Function f = it.next();
            if (f.getName().startsWith("FUN_") && !f.isThunk() && !f.isExternal()) {
                todo.add(f);
            }
        }

        JsonArray report = new JsonArray();
        int renamed = 0;
        for (Function f : todo) {
            if (monitor.isCancelled()) {
                break;
            }
            String original = f.getName();
            DecompileResults res = decomp.decompileFunction(f, 120, monitor);
            if (res == null || !res.decompileCompleted() || res.getDecompiledFunction() == null) {
                continue;
            }
            JsonObject body = new JsonObject();
            body.addProperty("pseudocode", res.getDecompiledFunction().getC());
            body.add("imports", gson.toJsonTree(calledImports(f)));
            body.add("strings", gson.toJsonTree(stringLiterals(f)));

            HttpRequest req = HttpRequest.newBuilder(URI.create(url + "/predict"))
                .timeout(Duration.ofSeconds(120))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(gson.toJson(body)))
                .build();
            HttpResponse<String> resp = client.send(req, HttpResponse.BodyHandlers.ofString());
            if (resp.statusCode() != 200) {
                printerr("server returned " + resp.statusCode() + " for " + original);
                continue;
            }
            JsonObject answer = gson.fromJson(resp.body(), JsonObject.class);
            String name = answer.get("name").getAsString();
            double confidence = answer.get("confidence").getAsDouble();

            boolean doRename = !name.isEmpty() && confidence >= threshold;
            if (doRename) {
                try {
                    f.setName(name, SourceType.ANALYSIS);
                    f.setComment("original name: " + original
                        + String.format(" (name-recovery confidence %.3f)", confidence));
                    renamed++;
                }
                catch (Exception e) {
                    printerr("could not rename " + original + ": " + e.getMessage());
                    doRename = false;
                }
            }
            JsonObject row = new JsonObject();
            row.addProperty("address", Long.toHexString(f.getEntryPoint().getOffset()));
            row.addProperty("original_name", original);
            row.addProperty("predicted_name", name);
            row.addProperty("confidence", confidence);
            row.addProperty("renamed", doRename);
            row.addProperty("name_in_program", f.getName());
            row.addProperty("comment", f.getComment());
            report.add(row);
        }

        println("RenameFunctions: renamed " + renamed + " of " + todo.size() + " FUN_* functions");
        if (reportPath != null) {
            JsonObject root = new JsonObject();
            root.addProperty("image_base", Long.toHexString(currentProgram.getImageBase().getOffset()));
            root.addProperty("threshold", threshold);
            root.addProperty("n_fun_functions", todo.size());
            root.add("functions", report);
            try (Writer w = new FileWriter(reportPath)) {
                gson.toJson(root, w);
            }
        }
    }
}
