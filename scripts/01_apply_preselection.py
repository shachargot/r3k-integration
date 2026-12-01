import ROOT
import os
import yaml
import numpy as np
import pandas as pd
import argparse
import json

# --------------------------------------------------------------------------------
# C++ HELPER (Unchanged)
# --------------------------------------------------------------------------------
def declare_cpp_helper(trigger_data):
    if hasattr(ROOT, 'assign_path'): return
    paths = list(trigger_data.keys())
    fractions = [trigger_data[k][0] for k in paths]
    norm_fracs = np.array(fractions) / sum(fractions)
    cdf = np.cumsum(norm_fracs)

    cpp_code = f'''
    #include <vector>
    #include <string>
    std::string assign_path(double rand) {{
        const std::vector<std::string> paths = {{ {", ".join(f'"{p}"' for p in paths)} }};
        const std::vector<double> cdf = {{ {", ".join(str(x) for x in cdf)} }};
        for (size_t i = 0; i < cdf.size(); ++i) {{
            if (rand < cdf[i]) return paths[i];
        }}
        return paths.back();
    }}
    '''
    ROOT.gInterpreter.Declare(cpp_code)

# Hash for random number generation
ROOT.gInterpreter.Declare("""
float hashToUniform(ULong64_t event, unsigned int seed = 42) {
    ULong64_t hash = event + seed;
    hash ^= hash >> 33;
    hash *= 0xff51afd7ed558ccdULL;
    hash ^= hash >> 33;
    hash *= 0xc4ceb9fe1a85ec53ULL;
    hash ^= hash >> 33;
    return (hash & 0xFFFFFFFF) / 4294967296.0;  // Map to [0,1)
}
""")

def load_json_as_set(json_path):
    """Convert CMSSW JSON to a set of (run, lumi) tuples."""
    with open(json_path) as f:
        golden = json.load(f)
    valid = set()
    for run_str, ls_ranges in golden.items():
        run = int(run_str)
        for lo, hi in ls_ranges:
            for ls in range(lo, hi + 1):
                valid.add((run, ls))
    return valid

def register_lumi_filter(json_path):
    valid_ls = load_json_as_set(json_path)

    if not hasattr(ROOT, 'addLumiKey'):
        ROOT.gInterpreter.Declare('''
        #include <unordered_set>
        std::unordered_set<unsigned long long> gLumiMask;

        void addLumiKey(unsigned long long key) {
            gLumiMask.insert(key);
        }

        bool isGoodLumi(unsigned int run, unsigned int luminosityBlock) {
            unsigned long long key = (static_cast<unsigned long long>(run) << 32)
                                   | static_cast<unsigned long long>(luminosityBlock);
            return gLumiMask.count(key) > 0;
        }
        ''')

    ROOT.gLumiMask.clear()
    for run, ls in valid_ls:
        key = (int(run) << 32) | int(ls)
        ROOT.addLumiKey(key)

    # entries = ', '.join(
    #     f'(static_cast<unsigned long long>({run}) << 32) | static_cast<unsigned long long>({ls})'
    #     for run, ls in sorted(valid_ls)
    # )

    # cpp_code = f'''
    # #include <unordered_set>

    # bool isGoodLumi(unsigned int run, unsigned int luminosityBlock) {{
    #     static const std::unordered_set<unsigned long long> valid_ls = {{
    #         {entries}
    #     }};
    #     unsigned long long key = (static_cast<unsigned long long>(run) << 32) 
    #                            | static_cast<unsigned long long>(luminosityBlock);
    #     return valid_ls.count(key) > 0;
    # }}
    # '''
    # ROOT.gInterpreter.Declare(cpp_code)

def register_lumi_to_path(trigger_data, path_jsons):
    """
    trigger_data: config['trigger']['fractions']  -> {key: [frac, l1, hlt]}
    path_jsons:   {key: path_to_exclusive_json}, same keys as trigger_data
    Each (run, LS) maps to the index of its assigned key in trigger_data order.
    """
    if not hasattr(ROOT, 'lumiToPathIdx'):
        ROOT.gInterpreter.Declare('''
        #include <unordered_map>
        std::unordered_map<unsigned long long, int> gLumiToPath;
        void addLumiPath(unsigned long long key, int idx) { gLumiToPath[key] = idx; }
        int lumiToPathIdx(unsigned int run, unsigned int ls) {
            unsigned long long key = (static_cast<unsigned long long>(run) << 32)
                                   | static_cast<unsigned long long>(ls);
            auto it = gLumiToPath.find(key);
            return it == gLumiToPath.end() ? -1 : it->second;
        }
        ''')
    ROOT.gLumiToPath.clear()

    keys = list(trigger_data.keys())
    if set(keys) != set(path_jsons):
        raise ValueError(f"key mismatch: {set(keys) ^ set(path_jsons)}")

    owner = {}
    for idx, key in enumerate(keys):
        for run, ls in load_json_as_set(path_jsons[key]):
            k = (int(run) << 32) | int(ls)
            if k in owner:   # exclusive JSONs must not overlap
                raise ValueError(f"run {run} LS {ls} in both {owner[k]} and {key}")
            owner[k] = key
            ROOT.addLumiPath(k, idx)
    print(f"registered {len(owner)} LS across {len(keys)} trigger combinations")
    return keys

def build_sf_expression(sf_bins):
    val_parts, err_parts = [], []
    for ptmin, ptmax, val, err in sf_bins:
        ptmax = float(ptmax)
        if ptmax == float('inf'): cond = f'(BToKEE_fit_l2_pt >= {ptmin})'
        else: cond = f'(BToKEE_fit_l2_pt >= {ptmin} && BToKEE_fit_l2_pt < {ptmax})'
        val_parts.append(f'{cond} ? {val}')
        err_parts.append(f'{cond} ? {err}')
    return ' : '.join(val_parts) + ' : 1.0', ' : '.join(err_parts) + ' : 0.0'

def load_path_sfs(config):
    path = config.get('trigger_sf_file')
    if not path:
        return None
    with open(path) as f:
        sfs = yaml.safe_load(f)['trigger_sf_per_path']
    for p, rows in sfs.items():                       # sanitise: unusable bins -> 1 +- 1
        for r in rows:
            if r[2] <= 0 or r[3] > 0.5:
                r[2], r[3] = 1.0, 1.0
    return sfs

def build_path_sf_expression(sf_cfg, selector):
    """selector: C++ expression giving the path key for this event (column name or string literal)."""
    v_parts, e_parts = [], []
    for p, rows in sf_cfg.items():
        v, e = build_sf_expression(rows)              # existing per-bin builder (uses BToKEE_fit_l2_pt)
        v_parts.append(f'({selector} == std::string("{p}")) ? ({v})')
        e_parts.append(f'({selector} == std::string("{p}")) ? ({e})')
    return ' : '.join(v_parts) + ' : 1.0', ' : '.join(e_parts) + ' : 0.0'

def build_true_pu_weights(pu_dir, path_keys, mc_files, mc_tree="Events"):
    """Per-path true-PU weights; returns the C++ ferrtion name to call as puw(path_idx, nTrueInt)."""
    if hasattr(ROOT, 'puw'):
        return
    nb, lo, hi = 100, 0., 100.
    h_mc = ROOT.RDataFrame(mc_tree, mc_files).Histo1D(
        ROOT.RDF.TH1DModel("h_mc_pu", "", nb, lo, hi), "Pileup_nTrueInt").GetValue()
    h_mc.Scale(1. / h_mc.Integral())
    rows = []
    for key in path_keys:
        f = ROOT.TFile.Open(f"{pu_dir}/pu_data_{key}.root")
        h = f.Get("pileup"); h.Scale(1. / h.Integral())
        w = [h.GetBinContent(b) / h_mc.GetBinContent(b) if h_mc.GetBinContent(b) > 0 else 0.
             for b in range(1, nb + 1)]
        rows.append("{" + ",".join(f"{x:.6g}" for x in w) + "}")
        f.Close()
    ROOT.gInterpreter.Declare(f"""
    const double gTruePUw[{len(path_keys)}][{nb}] = {{ {", ".join(rows)} }};
    double puw(int path, float ntrue) {{
        int b = (int)ntrue; if (path < 0 || b < 0 || b >= {nb}) return 0.;
        return gTruePUw[path][b];
    }}""")

def build_PUweight_expression(data_path, jpsi_mc_path, config, args):
    bins = 50
    ranges = [0, 100]
    model = ROOT.RDF.TH1DModel("Npv", ";PV_npvs;Events", bins, ranges[0], ranges[1])
    # mask = config['q2_cuts']['jpsi'] + ' && ' + config['preselection']['triplet'] + ' && ' + config['preselection']['bdt_score']

    df_data = ROOT.RDataFrame("Events", data_path)
    df_mc = ROOT.RDataFrame("Events", jpsi_mc_path)

    if args.lumi_json:
        df_data = df_data.Filter('isGoodLumi(run, luminosityBlock)')
    
    trigger_data = config['trigger']['fractions'][args.era]
    if args.mode == 'mix':
        others = [f'({v[1]} && {v[2]})' for k,v in trigger_data.items()]
        trig_filter_string_data = ' || '.join(others)       
         
        ROOT.gRandom.SetSeed(config['random_seed'])
        declare_cpp_helper(trigger_data)

        # Define random assignment on the FULL dataset
        df_mc = df_mc.Define('rand', f'hashToUniform(event, {config["random_seed"]})') \
               .Define('assigned_path', 'assign_path(rand)')

        # Define individual pass columns
        pass_cols = []
        for key, val in trigger_data.items():
            l1, hlt = val[1], val[2]
            col_name = f'{key}_pass'
            df_mc = df_mc.Define(col_name, f'(assigned_path == "{key}") && ({l1} && {hlt})')
            pass_cols.append(col_name)

        # The filter string is just OR of these columns
        trig_filter_string_mc = ' || '.join(pass_cols)
    elif args.mode == 'single':
        target = args.target_trigger
        trig_filter_string_data = f'{trigger_data[target][1]} && {trigger_data[target][2]}'
        trig_filter_string_mc = f'{trigger_data[target][1]} && {trigger_data[target][2]}'

    mask_data = f'{config["q2_cuts"]["jpsi"]} && ({trig_filter_string_data})'
    mask_mc = f'{config["q2_cuts"]["jpsi"]} && ({trig_filter_string_mc})' 
    
    df_data = df_data.Filter(mask_data)
    df_mc = df_mc.Filter(mask_mc)
    
    h_mc_ptr   = df_mc.Histo1D(model, "PV_npvs")
    h_data_ptr = df_data.Histo1D(model, "PV_npvs")

    ROOT.RDF.RunGraphs([h_mc_ptr, h_data_ptr]) 

    th1_mc = h_mc_ptr.GetValue()
    th1_data = h_data_ptr.GetValue()

    integral_mc   = th1_mc.Integral()
    integral_data = th1_data.Integral()

    if integral_mc > 0:
        th1_mc.Scale(1.0 / integral_mc)
    if integral_data > 0:
        th1_data.Scale(1.0 / integral_data)

    values_mc   = np.array([th1_mc.GetBinContent(i)   for i in range(1, bins + 1)])
    values_data = np.array([th1_data.GetBinContent(i)  for i in range(1, bins + 1)])
    edges       = np.array([th1_mc.GetBinLowEdge(i)    for i in range(1, bins + 2)]) 

    weights = np.divide(values_data, values_mc, out=np.ones_like(values_data), where=values_mc > 1e-10)

    val_parts = []
    for i, val in enumerate(weights):
        cond = f'(PV_npvs >= {edges[i]} && PV_npvs < {edges[i+1]})'
        val_parts.append(f'{cond} ? {val}')
    return ' : '.join(val_parts) + ' : 1.0'

def run_kinematic_validation(df_base, df_thinned, trigger_data, sample_name, out_dir):
    """
    Validates that the hash-based thinning does not distort the kinematic phase space.
    """
    print(f"  -> Running Lumi-Thinning Validation for {sample_name}...")
    
    # Define the physical "OR" of all triggers (ignoring the hash assignment)
    physical_cond = " || ".join([f"({v[1]} && {v[2]})" for v in trigger_data.values()])
    df_physical = df_base.Filter(physical_cond, "Physical Trigger Pass")

    # Book the histograms (Lazy)
    # Adjust the bins (50, 0, 50) based on your typical sub-leading lepton pT range
    model = ROOT.RDF.TH1DModel(f"val_pt", "Sub-leading Lepton pT;p_{T} [GeV];Normalized Events", 50, 0, 50)
    
    h_phys_ptr = df_physical.Histo1D(model, "BToKEE_fit_l2_pt")
    h_thinned_ptr = df_thinned.Histo1D(model, "BToKEE_fit_l2_pt")

    # Trigger the event loops concurrently
    ROOT.RDF.RunGraphs([h_phys_ptr, h_thinned_ptr])

    h_phys = h_phys_ptr.GetValue()
    h_thinned = h_thinned_ptr.GetValue()

    # Normalize
    if h_phys.Integral() > 0: h_phys.Scale(1.0 / h_phys.Integral())
    if h_thinned.Integral() > 0: h_thinned.Scale(1.0 / h_thinned.Integral())

    # Plotting
    ROOT.gROOT.SetBatch(True)
    c = ROOT.TCanvas(f"c_val_{sample_name}", "Validation", 800, 800)
    
    p1 = ROOT.TPad("p1", "p1", 0, 0.3, 1, 1)
    p1.SetBottomMargin(0.02)
    p1.Draw()
    p1.cd()

    h_phys.SetLineColor(ROOT.kBlack)
    h_phys.SetLineWidth(2)
    h_phys.SetStats(0)
    h_phys.SetTitle(f"Lumi-Thinning Validation: {sample_name}")
    h_phys.Draw("HIST")

    h_thinned.SetLineColor(ROOT.kRed)
    h_thinned.SetMarkerStyle(20)
    h_thinned.Draw("SAME P")

    # Legend
    leg = ROOT.TLegend(0.6, 0.7, 0.88, 0.88)
    leg.AddEntry(h_phys, "Physical Pass (All)", "l")
    leg.AddEntry(h_thinned, "Thinned (Assigned)", "p")
    leg.Draw()

    c.cd()
    p2 = ROOT.TPad("p2", "p2", 0, 0, 1, 0.3)
    p2.SetTopMargin(0.02)
    p2.SetBottomMargin(0.3)
    p2.Draw()
    p2.cd()

    # Ratio Plot
    h_ratio = h_thinned.Clone("h_ratio")
    h_ratio.Divide(h_phys)
    h_ratio.SetTitle("")
    h_ratio.GetYaxis().SetRangeUser(0.5, 1.5)
    h_ratio.GetYaxis().SetTitle("Thinned / Physical")
    h_ratio.GetYaxis().SetTitleSize(0.1)
    h_ratio.GetYaxis().SetTitleOffset(0.4)
    h_ratio.GetYaxis().SetLabelSize(0.08)
    h_ratio.GetXaxis().SetTitleSize(0.12)
    h_ratio.GetXaxis().SetLabelSize(0.1)
    h_ratio.SetStats(0)
    h_ratio.Draw("P")

    line = ROOT.TLine(0, 1, 50, 1)
    line.SetLineStyle(2)
    line.Draw()

    # Save
    os.makedirs(os.path.join(out_dir, "validation"), exist_ok=True)
    c.SaveAs(os.path.join(out_dir, "validation", f"val_pt_{sample_name}.png"))
    c.Close()

# --------------------------------------------------------------------------------
# MAIN PROCESSING LOGIC
# --------------------------------------------------------------------------------
def process_file(file_info, config, base_output_dir, args, PUweight):
    input_path = file_info['path']
    sample_name = file_info['name']
    is_data = file_info.get('is_data', False)
    target_regions = file_info.get('regions', ['none']) # Default to list

    if not os.path.exists(input_path):
        print(f"Skipping missing: {input_path}")
        return []

    print(f"\nProcessing {sample_name}...")
    
    # 0. Load Dataframe
    df = ROOT.RDataFrame("Events", input_path)
    
    if is_data and args.lumi_json:
        df = df.Filter('isGoodLumi(run, luminosityBlock)', 'Lumi JSON mask')

    # -----------------------------------------------------------------------
    # CRITICAL STEP 1: GLOBAL DEFINITIONS (Must happen BEFORE filtering)
    # This ensures random numbers are assigned to the same Event IDs regardless of cuts
    # -----------------------------------------------------------------------
    
    # Define Weights
    if is_data:
        df = df.Define('FONLLweight', '1.0') \
               .Define('FONLLweight_Up', '0.0') \
               .Define('FONLLweight_Down', '0.0') \
               .Define('trigger_sf_value', '1.0') \
               .Define('trigger_sf_error', '0.0').Define('trigger_sf_error_sq', '0.0') \
               .Define('total_weight', '1.0').Define('total_weight_sq', '1.0')
        if args.pileupWeight:
            df = df.Define('PU_weight', '1.0').Define('PU_FONLL_weight', '1.0')
    else:
        trig_sf_val, trig_sf_err = build_sf_expression(config['trigger_sf_params']['bins']) 
        
        if 'FONLLweight' not in [str(c) for c in df.GetColumnNames()]:
             df = df.Define('FONLLweight', '1.0') \
                    .Define('FONLLweight_Up', '0.0') \
                    .Define('FONLLweight_Down', '0.0') 

        if not args.rel_sf:
            df = df.Define('trigger_sf_value', trig_sf_val) \
                   .Define('trigger_sf_error', trig_sf_err).Define('trigger_sf_error_sq', 'trigger_sf_error * trigger_sf_error')
        
        # if args.pileupWeight:
        #     df = df.Define('PU_weight', PUweight).Define('PU_FONLL_weight', 'FONLLweight * PU_weight')
        #     if not args.rel_sf: df = df.Define('total_weight', 'FONLLweight * trigger_sf_value * PU_weight')
        # elif not args.rel_sf:
        #      df = df.Define('total_weight', 'FONLLweight * trigger_sf_value')

    # Define Trigger Columns (The "Fragile" Part)
    trigger_data = config['trigger']['fractions'][args.era]
    
    # Case A: MC Mixture (Requires Random Generation on raw DF)
    if not is_data and args.mode == 'mix':
        ROOT.gRandom.SetSeed(config['random_seed'])
        declare_cpp_helper(trigger_data)
        
        # Define random assignment on the FULL dataset
        # df = df.Define('rand', 'gRandom->Rndm()') \
        df = df.Define('rand', f'hashToUniform(event, {config["random_seed"]})') \
               .Define('assigned_path', 'assign_path(rand)')

        # Define individual pass columns
        pass_cols = []
        for key, val in trigger_data.items():
            l1, hlt = val[1], val[2]
            col_name = f'{key}_pass'
            df = df.Define(col_name, f'(assigned_path == "{key}") && ({l1} && {hlt})')
            pass_cols.append(col_name)
        
        # The filter string is just OR of these columns
        trig_filter_string = ' || '.join(pass_cols)

    # Case B: MC Single / Data (Logic-based, no new columns needed immediately)
    elif not is_data and args.mode == 'single':
        target = args.target_trigger
        l1_t, hlt_t = trigger_data[target][1], trigger_data[target][2]
        
        # OLD LOGIC (N-1):
        # reject = f'!({l1_t} && {hlt_t})'
        # others = [f'({v[1]} && {v[2]})' for k,v in trigger_data.items()]
        # pass_any = '(' + ' || '.join(others) + ')'
        # trig_filter_string = f'{reject} && {pass_any}'
        
        # NEW LOGIC (Pure Selection):
        # "Keep events where THIS trigger fired."
        # (We do not care if other triggers also fired)

        trig_filter_string = f'({l1_t} && {hlt_t})'

    else: # Data
        if args.mode == 'single':
            target = args.target_trigger
            trig_filter_string = f'{trigger_data[target][1]} && {trigger_data[target][2]}'
        else:
            keys = list(trigger_data.keys())   # same order as in register_lumi_to_path
            or_string = ' || '.join(f'({v[1]} && {v[2]})' for v in trigger_data.values())
    
            if args.data_trigger == 'assigned':
                df = df.Define('assigned_idx', 'lumiToPathIdx(run, luminosityBlock)')
                # Only the combination assigned to this event's lumisection
                assigned_string = ' || '.join(
                    f'(assigned_idx == {i} && {trigger_data[k][1]} && {trigger_data[k][2]})'
                    for i, k in enumerate(keys))
                trig_filter_string = assigned_string
            else:
                trig_filter_string = or_string

    if not is_data and args.pileupWeight: 
        if PUweight == "TRUE_PU":
            keys = list(trigger_data.keys())
            if args.mode == 'mix':
                idx_expr = " : ".join(f'(assigned_path == "{k}") ? {i}' for i, k in enumerate(keys)) + " : -1"
            else:
                idx_expr = str(keys.index(args.target_trigger))
            df = df.Define('path_idx', idx_expr).Define('PU_weight', 'puw(path_idx, Pileup_nTrueInt)')
        else:
            df = df.Define('PU_weight', PUweight)               # old nPV-based expression
        df = df.Define('PU_FONLL_weight', 'FONLLweight * PU_weight')

    if not is_data and args.rel_sf:
        path_sfs = load_path_sfs(config)
        if path_sfs is None:                                   # fall back to the old single table
            sf_v, sf_e = build_sf_expression(config['trigger_sf_params']['bins'])
        elif args.mode == 'mix':
            sf_v, sf_e = build_path_sf_expression(path_sfs, 'assigned_path')
        else:
            sf_v, sf_e = build_path_sf_expression(path_sfs, f'std::string("{args.target_trigger}")')
        df = (df.Define('trigger_sf_value', sf_v)
                .Define('trigger_sf_error', sf_e)
                .Define('trigger_sf_error_sq', 'trigger_sf_error * trigger_sf_error'))

    if not is_data:
        base = 'FONLLweight * PU_weight' if args.pileupWeight else 'FONLLweight'
        df = df.Define('total_weight', f'{base} * trigger_sf_value').Define('total_weight_sq', 'total_weight * total_weight')


    # -----------------------------------------------------------------------
    # STEP 2: SEQUENTIAL FILTERING
    # -----------------------------------------------------------------------
    # A. Triplet Cuts
    df_triplet = df.Filter(config['preselection']['triplet'])

    if is_data and args.mode == 'mix' and args.data_trigger == 'assigned':
        n_unassigned_ptr = df_triplet.Filter('assigned_idx == -1').Count()
        n_or_ptr         = df_triplet.Filter(or_string).Count()
        n_assigned_ptr   = df_triplet.Filter(assigned_string).Count()
        n_or_only_ptr    = df_triplet.Filter(f'({or_string}) && !({assigned_string})').Count()
        ROOT.RDF.RunGraphs([n_unassigned_ptr, n_or_ptr, n_assigned_ptr, n_or_only_ptr])
        print(f"  [{sample_name}] post-triplet: unassigned LS events = {n_unassigned_ptr.GetValue()}")
        print(f"  [{sample_name}] OR = {n_or_ptr.GetValue()}, assigned = {n_assigned_ptr.GetValue()}, "
              f"OR-only = {n_or_only_ptr.GetValue()} "
              f"({100*n_or_only_ptr.GetValue()/max(n_or_ptr.GetValue(),1):.1f}%)")

    # B. Trigger Filter (Using the string prepared above)
    df_trig = df_triplet.Filter(trig_filter_string)

    if args.validate_lumi and not is_data and args.mode == 'mix':
        # Pass the pre-trigger dataframe (df_triplet) and post-trigger dataframe (df_trig)
        run_kinematic_validation(df_triplet, df_trig, trigger_data, sample_name, base_output_dir)

    # C. Preselection & Anti-D0
    df_presel = df_trig.Filter(config['preselection']['bdt_score'])
    # df_antid0 = df_presel.Filter(config['preselection']['anti_d0'])
    # df_quad = df_antid0.Filter(config['preselection']['quadruplet'])
    df_quad = df_presel.Filter(config['preselection']['quadruplet'])
    

    # -----------------------------------------------------------------------
    # STEP 3: REGION LOOP (Branching Paths)
    # -----------------------------------------------------------------------
    file_results = []

    # Calculate common counts once
    count_before_ptr = df.Sum('FONLLweight')
    count_triplet_ptr = df_triplet.Sum('FONLLweight')
    count_trig_ptr = df_trig.Sum('FONLLweight')
    sow_pu_ptr = df_trig.Sum('PU_FONLL_weight') if args.pileupWeight else count_trig_ptr
    sow_trig_ptr = df_trig.Sum('total_weight')
    sow_trig_err_ptr = df_trig.Sum('total_weight_sq')
    sow_presel_ptr = df_presel.Sum('total_weight')

    n_trig_ptr = df_trig.Count()
    n_presel_ptr = df_presel.Count()

    sow_quad_ptr = df_quad.Sum('total_weight')

    region_ptrs = []
    for region in target_regions:
        # Determine output path
        region_dir = os.path.join(base_output_dir, region)
        os.makedirs(region_dir, exist_ok=True)
        
        mode_suffix = f"_{args.target_trigger}" if args.mode == 'single' else "_mix"
        out_name = os.path.basename(input_path).replace('.root', f'_skimmed{mode_suffix}.root')
        out_path = os.path.join(region_dir, out_name)

        # Apply Region-Specific Q2 Cut
        if region == 'lowq2':
            df_antid0 = df_quad.Filter(config['preselection']['anti_d0'])
        else: 
            df_antid0 = df_quad
        q2_cut_str = config['q2_cuts'].get(region, "1")
        df_final = df_antid0.Filter(q2_cut_str)
        # df_final = df_presel.Filter(q2_cut_str)
       
        sow_antid0_ptr = df_antid0.Sum('total_weight')
        
        # Count Final
        sow_final_ptr = df_final.Sum('total_weight')

        region_ptrs.append((region, out_path, df_final, sow_antid0_ptr, sow_final_ptr))

    all_lazy = [
        count_before_ptr, count_triplet_ptr, count_trig_ptr, 
        sow_trig_ptr, sow_trig_err_ptr, sow_presel_ptr, n_trig_ptr, n_presel_ptr, sow_quad_ptr,
    ]
    if args.pileupWeight:
        all_lazy.append(sow_pu_ptr)
    for _, _, _, sow_antid0_ptr, sow_final_ptr in region_ptrs:
        all_lazy.extend([sow_antid0_ptr, sow_final_ptr])

    ROOT.RDF.RunGraphs(all_lazy)

    count_before  = count_before_ptr.GetValue()
    count_triplet = count_triplet_ptr.GetValue()
    count_trig    = count_trig_ptr.GetValue()
    sow_pu        = sow_pu_ptr.GetValue()
    sow_trig      = sow_trig_ptr.GetValue()
    sow_trig_err  = np.sqrt(sow_trig_err_ptr.GetValue())
    sow_presel    = sow_presel_ptr.GetValue()
    n_trig        = n_trig_ptr.GetValue()
    n_presel      = n_presel_ptr.GetValue()
    sow_quad      = sow_quad_ptr.GetValue()

    for region, out_path, df_final, sow_antid0_ptr, sow_final_ptr in region_ptrs:
        sow_antid0 = sow_antid0_ptr.GetValue()
        sow_final  = sow_final_ptr.GetValue()

        # Log
        file_results.append({
            'Sample Name': sample_name,
            'Region': region,
            'Trigger_Mode': args.target_trigger if args.mode == 'single' else 'Mixture',
            'Before': count_before,
            'After_Triplet': count_triplet,
            'After_Trigger': count_trig,
            'SumWeights_PU': sow_pu,
            'SumWeights_Trigger': sow_trig,
            'SumWeights_squared': sow_trig_err, 
            'After_PreselBDT': sow_presel,
            'After_Quadruplet': sow_quad,
            'After_AntiD0': sow_antid0,
            'After_Q2': sow_final
        })

        print(f"  -> Saving {region} region to {out_path}")
        opts = ROOT.RDF.RSnapshotOptions()
        opts.fMode = "RECREATE"
        df_final.Snapshot("Events", out_path, "", opts)

    return file_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='../config/cuts.yml')
    parser.add_argument('--samples', default='../config/samples.yml')
    parser.add_argument('--mode', choices=['mix', 'single'], default='mix')
    parser.add_argument('--target_trigger', default=None)
    parser.add_argument('--output', default='/eos/cms/store/group/phys_bphys/DiElectronX/sgottlie/r3k-integration/pre_bdt_ntuples')
    parser.add_argument('-pu', '--pileupWeight', action='store_true')
    parser.add_argument('--skipData', action='store_true')
    parser.add_argument('--validate_lumi', action='store_true', help="Run MC thinning kinematic validation")
    parser.add_argument('--lumi_json', default=None, help='Path to exclusive lumi JSON for data (e.g. L1_6p5_HLT_4p5_Excl_Golden_fixed.json)')
    parser.add_argument('--data_trigger', choices=['or', 'assigned'], default='or')
    parser.add_argument('--path_jsons', default=None,
                    help='yaml/json file mapping trigger key -> exclusive LS json')
    parser.add_argument('--era', choices=['2022', '2023', 'preEE', 'postEE', 'preBPix', 'postBPix'], default='2023')
    parser.add_argument('--pu_dir', default=None,
                    help='directory with pu_data_<path>.root from pileupCalc.py; enables true-PU weights')
    parser.add_argument('--rel_sf', action='store_true')
    args = parser.parse_args()

    ROOT.ROOT.EnableImplicitMT()

    with open(args.config) as f: config = yaml.safe_load(f)
    with open(args.samples) as f: sample_list = yaml.safe_load(f)
    samples = {s["name"]: s for s in sample_list["samples"]}

    if args.data_trigger == 'assigned':
        with open(args.path_jsons) as f:
            path_jsons = yaml.safe_load(f)
        register_lumi_to_path(config['trigger']['fractions'][args.era], path_jsons)

    if args.mode == 'single' and not args.target_trigger:
        raise ValueError("Single mode requires --target_trigger")

    all_results = []        
    PU_weight = ""
    if args.lumi_json:
        register_lumi_filter(args.lumi_json)
    if args.pileupWeight: 
        if args.pu_dir:
            mc_pu_files = samples["jpsi_resonant"]["path"]          # MC profile of the campaign
            build_true_pu_weights(args.pu_dir, list(config['trigger']['fractions'][args.era].keys()), mc_pu_files)
            PU_weight = "TRUE_PU"                                   # marker: use puw(path_idx, Pileup_nTrueInt)
        else:
            PU_weight = build_PUweight_expression(samples["data"]["path"], samples["jpsi_resonant"]["path"], config, args)
    for entry in sample_list['samples']:
        if 'data' in entry['name'] and args.skipData: 
            continue
        res_list = process_file(entry, config, args.output, args, PU_weight)
        all_results.extend(res_list)

    # Log Saving
    os.makedirs('../data/logs', exist_ok=True)
    log_name = f'cutflow_step1_{args.mode}.csv'
    if args.mode == 'single':
        log_name = f'cutflow_step1_{args.target_trigger}_{args.era}.csv' 
    else:
        log_name = f'cutflow_step1_mix_{args.era}.csv'
    
    pd.DataFrame(all_results).to_csv(os.path.join('../data/logs', log_name), index=False)
