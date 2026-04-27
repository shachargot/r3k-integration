import ROOT
import os
import yaml
import numpy as np
import pandas as pd
import argparse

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


def build_sf_expression(sf_bins):
    val_parts, unc_parts = [], []
    for ptmin, ptmax, val, unc in sf_bins:
        ptmax = float(ptmax)
        if ptmax == float('inf'): cond = f'(BToKEE_fit_l2_pt >= {ptmin})'
        else: cond = f'(BToKEE_fit_l2_pt >= {ptmin} && BToKEE_fit_l2_pt < {ptmax})'
        val_parts.append(f'{cond} ? {val}')
        unc_parts.append(f'{cond} ? {unc}')
    return ' : '.join(val_parts) + ' : 1.0', ' : '.join(unc_parts) + ' : 0.0'

def build_PUweight_expression(data_path, jpsi_mc_path, config, args):
    bins = 50
    ranges = [0, 100]
    model = ROOT.RDF.TH1DModel("Npv", ";PV_npvs;Events", bins, ranges[0], ranges[1])
    # mask = config['q2_cuts']['jpsi'] + ' && ' + config['preselection']['triplet'] + ' && ' + config['preselection']['bdt_score']

    df_data = ROOT.RDataFrame("Events", data_path)
    df_mc = ROOT.RDataFrame("Events", jpsi_mc_path)
    
    trigger_data = config['trigger']['fractions']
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
    
    th1_mc   = df_mc.Histo1D(model, "PV_npvs").GetValue()
    th1_data = df_data.Histo1D(model, "PV_npvs").GetValue()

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
               .Define('trigger_sf_error', '0.0') \
               .Define('total_weight', '1.0')
    else:
        trig_sf_val, trig_sf_unc = build_sf_expression(config['trigger_sf_params']['bins']) 
        
        if 'FONLLweight' not in [str(c) for c in df.GetColumnNames()]:
             df = df.Define('FONLLweight', '1.0') \
                    .Define('FONLLweight_Up', '0.0') \
                    .Define('FONLLweight_Down', '0.0') 

        df = df.Define('trigger_sf_value', trig_sf_val) \
               .Define('trigger_sf_error', trig_sf_unc)
        
        if len(PUweight) > 0:
            df = df.Define('PU_weight', PUweight)
            df = df.Define('total_weight', 'FONLLweight * trigger_sf_value * PU_weight')
        else:
            df = df.Define('total_weight', 'FONLLweight * trigger_sf_value')

    # Define Trigger Columns (The "Fragile" Part)
    trigger_data = config['trigger']['fractions']
    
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
            others = [f'({v[1]} && {v[2]})' for k,v in trigger_data.items()]
            trig_filter_string = ' || '.join(others)

    # -----------------------------------------------------------------------
    # STEP 2: SEQUENTIAL FILTERING
    # -----------------------------------------------------------------------
    # A. Triplet Cuts
    df_triplet = df.Filter(config['preselection']['triplet'])

    # B. Trigger Filter (Using the string prepared above)
    df_trig = df_triplet.Filter(trig_filter_string)

    # C. Preselection & Anti-D0
    df_presel = df_trig.Filter(config['preselection']['bdt_score'])
    # df_antid0 = df_presel.Filter(config['preselection']['anti_d0'])
    # df_quad = df_antid0.Filter(config['preselection']['quadruplet'])
    # df_quad = df_presel.Filter(config['preselection']['quadruplet'])
    

    # -----------------------------------------------------------------------
    # STEP 3: REGION LOOP (Branching Paths)
    # -----------------------------------------------------------------------
    file_results = []

    # Calculate common counts once
    count_before = df.Sum('FONLLweight').GetValue()
    count_triplet = df_triplet.Sum('FONLLweight').GetValue()
    count_trig = df_trig.Sum('FONLLweight').GetValue()
    sow_trig = df_trig.Sum('total_weight').GetValue()
    sow_presel = df_presel.Sum('total_weight').GetValue()

    n_trig = df_trig.Count().GetValue()
    n_presel = df_presel.Count().GetValue()
    
    # Check if total_weight is being redefined somehow

    # sow_antid0 = df_antid0.Sum('total_weight').GetValue()
    # sow_quad = df_quad.Sum('total_weight').GetValue()

    for region in target_regions:
        # Determine output path
        region_dir = os.path.join(base_output_dir, region)
        os.makedirs(region_dir, exist_ok=True)
        
        mode_suffix = f"_{args.target_trigger}" if args.mode == 'single' else "_mix"
        out_name = os.path.basename(input_path).replace('.root', f'_skimmed{mode_suffix}.root')
        out_path = os.path.join(region_dir, out_name)

        # Apply Region-Specific Q2 Cut
        # if region == 'lowq2':
        #     df_antid0 = df_quad.Filter(config['preselection']['anti_d0'])
        # else: 
        #     df_antid0 = df_quad
        q2_cut_str = config['q2_cuts'].get(region, "1")
        # df_final = df_antid0.Filter(q2_cut_str)
        df_final = df_presel.Filter(q2_cut_str)
       
        # sow_antid0 = df_antid0.Sum('total_weight').GetValue()
        
        # Count Final
        sow_final = df_final.Sum('total_weight').GetValue()

        # Log
        file_results.append({
            'Sample Name': sample_name,
            'Region': region,
            'Trigger_Mode': args.target_trigger if args.mode == 'single' else 'Mixture',
            'Before': count_before,
            'After_Triplet': count_triplet,
            'After_Trigger': count_trig,
            'SumWeights_Trigger': sow_trig,
            'After_PreselBDT': sow_presel,
        #    'After_Quadruplet': sow_quad,
        #    'After_AntiD0': sow_antid0,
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
    args = parser.parse_args()

    ROOT.ROOT.EnableImplicitMT()

    with open(args.config) as f: config = yaml.safe_load(f)
    with open(args.samples) as f: sample_list = yaml.safe_load(f)
    samples = {s["name"]: s for s in sample_list["samples"]}

    if args.mode == 'single' and not args.target_trigger:
        raise ValueError("Single mode requires --target_trigger")

    all_results = []        
    PU_weight = ""
    if args.pileupWeight: 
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
        log_name = f'cutflow_step1_{args.target_trigger}.csv' 
    else:
        log_name = f'cutflow_step1_mix.csv'
    
    pd.DataFrame(all_results).to_csv(os.path.join('../data/logs', log_name), index=False)
