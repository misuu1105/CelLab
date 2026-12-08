import streamlit as st
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from storage import save_simulation, load_simulation
from cel_core import (
    SimulationEngine,
    AutomataOracle,
    WorldState,
    LifeLikeSpec,
    GenerationsSpec,
    LangtonSpec,
    ForestFireSpec,
    CustomRuleSpec,
    TransitionClause,
    BoundaryCondition,
    Neighborhood,
    parse_spec,
    make_rng_state,
)
from cel_core.init_world import place_preset, random_grid, list_presets
from cel_ai.canonical import rule_family
from cel_ai.predict import AIAnswerer, NOT_COMPARABLE
from cel_ai.rule_catalog import curated_rules

#configurarea ferestrei din browser, prima instructiune streamlit din fisier
st.set_page_config(
    page_title="CelLab - Cellular Automata",
    layout="wide"
)

#maparea optiunilor din meniu la instante concrete dde reguli
SPEC_MAP={
    "Game of Life": LifeLikeSpec(),
    "Brian's Brain": GenerationsSpec(),
    "Langton's Ant": LangtonSpec(),
    "Forest Fire": ForestFireSpec(p_growth=0.02, p_lightning=0.001),
}

#template json implicit pt automat custom
DEFAULT_CUSTOM_JSON=json.dumps({
    "kind":"custom",
    "name":"Custom Rule (ex: HighLife B36/S23)",
    "num_states":2,
    "state_names":["DEAD","ALIVE"],
    "neighborhood":"moore",
    "boundary":"toroidal",
    "fixed_boundary_state":0,
    "transitions":[
        {"from_state":1,"to_state":1,"neighbor_state":1,"min_neighbors":2,"max_neighbors":3,"probability":1.0},
        {"from_state":1,"to_state":0,"probability":1.0},
        {"from_state":0,"to_state":1,"neighbor_state":1,"min_neighbors":3,"max_neighbors":3,"probability":1.0},
        {"from_state":0,"to_state":1,"neighbor_state":1,"min_neighbors":6,"max_neighbors":6,"probability":1.0},
    ]
},indent=2)

#cache pt modelele ai ca sa nu le reincarcam la fiecare click
@st.cache_resource
def get_ai(warmup_k:int=1):
    return AIAnswerer.load("models",warmup_k=warmup_k)

#cache pt modelul jumpnet (ablation ireductibilitate)
@st.cache_resource
def get_jump_model(family:str):
    import torch
    from cel_ai.models.jump import JumpNet
    from cel_ai.utils import get_device, load_checkpoint
    ckpt=Path("models")/("jump.pt" if family=="clause" else "jump_langton.pt")
    if not ckpt.exists():
        return None,None
    dev=get_device()
    model,_=load_checkpoint(ckpt,JumpNet,device=dev)
    return model,dev

#catalogul de reguli custom din cel_ai
CATALOG_RULES={f"{r.rule_id} - {r.spec.name}":r for r in curated_rules()}

#functii auxiliare
def build_densities(spec, density:int, custom_densities=None):
    #construieste dictionarul de densitati pt orice nr de stari
    if custom_densities:
        return custom_densities
    ns=spec.num_states
    p_active=min(max(density/100.0,0.0),1.0)
    if ns==2:
        return {0:1.0-p_active,1:p_active}
    probs=np.zeros(ns,dtype=np.float64)
    probs[0]=1.0-p_active
    probs[1:]=p_active/(ns-1)
    probs=probs/probs.sum()
    return {i:float(probs[i]) for i in range(ns)}

def create_engine_from_spec(chosen_spec, size:int, density:int, history_flag:bool, init_mode:str="random", preset_name:str="glider", custom_grid=None, custom_densities=None):
    #creeaza instanta de simulationengine pt orice spec (predefinit sau custom)
    shape=(size,size)
    seed_val=getattr(chosen_spec,"seed",None)
    rng_state=make_rng_state(seed_val if seed_val is not None else 42) if chosen_spec.is_stochastic else None

    if custom_grid is not None:
        initial_state=WorldState(grid=custom_grid.astype(np.uint8),rng_state=rng_state)
    elif isinstance(chosen_spec,LangtonSpec):
        #pt langton, plasam presetul cu o furnica in centru
        initial_state=place_preset("single_ant",shape,direction=chosen_spec.default_direction)
    elif init_mode=="preset":
        initial_state=place_preset(preset_name,shape)
        if rng_state is not None:
            initial_state.rng_state=rng_state
    else:
        #pt restul o grila aleatoare cu densitate selectata
        dens=build_densities(chosen_spec,density,custom_densities)
        grid=random_grid(shape,dens)
        initial_state=WorldState(grid=grid,rng_state=rng_state)

    return SimulationEngine(
        spec=chosen_spec,
        initial_state=initial_state,
        store_history=history_flag,
    )

def create_initial_engine(selected_type:str, size:int, density:int, history_flag:bool):
    #creeaza instanta de simulationengine folosind generatorii din cel_core
    chosen_spec=SPEC_MAP[selected_type]
    shape=(size,size)

    if selected_type == "Langton's Ant":
        #pt langton, plasam presetul cu o furnica in centru
        initial_state=place_preset("single_ant",shape)
    else:
        #pt restul o grila aleatoare cu densitate selectata
        grid=random_grid(shape,{1:density/100.0})
        rng_state=make_rng_state(42) if chosen_spec.is_stochastic else None
        initial_state=WorldState(grid=grid,rng_state=rng_state)

    return SimulationEngine(
        spec=chosen_spec,
        initial_state=initial_state,
        store_history=history_flag,
    )

def parse_text_grid(text:str, allow_wildcard:bool=False)->np.ndarray:
    #parseaza o matrice din text (cifre separate prin spatii sau format ascii . #)
    lines=[ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Matricea este goala.")
    rows=[]
    for ln in lines:
        if " " in ln or "," in ln or "-1" in ln:
            parts=[p for p in ln.replace(","," ").split() if p]
            row=[int(p) for p in parts]
        else:
            lut={".":0,"#":1,"O":1,"*":-1}
            row=[int(ch) if ch.isdigit() else lut[ch] for ch in ln]
        rows.append(row)
    w=len(rows[0])
    if any(len(r)!=w for r in rows):
        raise ValueError("Toate liniile trebuie sa aiba aceeasi lungime.")
    arr=np.array(rows,dtype=np.int16 if allow_wildcard else np.uint8)
    if not allow_wildcard and (arr<0).any():
        raise ValueError("Valorile grilei trebuie sa fie >= 0.")
    return arr

def parse_uploaded_spec_or_state(raw_bytes:bytes):
    #accepta atat un json simplu de spec cat si un fisier salvat cu {"spec":...,"state":...}
    data=json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data,dict) and "spec" in data and "state" in data:
        spec=parse_spec(data["spec"])
        state_dict=data["state"]
        state=WorldState.from_dict(state_dict) if "grid" in state_dict else None
        return spec,state
    return parse_spec(data),None


PALETTE = np.array(
    [
        [255, 255, 255],  # 0: White
        [20, 50, 150],    # 1: Dark Blue
        [220, 40, 40],    # 2: Red
        [40, 180, 60],    # 3: Green
        [240, 140, 20],   # 4: Orange
        [140, 50, 190],   # 5: Purple
        [20, 190, 200],   # 6: Cyan
        [240, 220, 40],   # 7: Yellow
        [120, 120, 120],  # 8: Gray
        [140, 80, 40],    # 9: Brown
        [255, 130, 180],  # 10: Pink
        [100, 220, 130],  # 11: Mint
        [60, 120, 220],   # 12: Sky Blue
        [180, 180, 40],   # 13: Olive
        [180, 60, 100],   # 14: Crimson
        [40, 40, 40],     # 15: Charcoal
    ],
    dtype=np.uint8,
)


#functie ajutatoare care transforma o matrice de cifre intr o pagina colorata rgb
def grid_to_image(grid:np.ndarray, agents=None, cell_size:int=15)->np.ndarray:
    """
        În C++, matricea conținea doar 0 și 1.
        Ca să o afișăm pe ecran ca o imagine clară, o convertim într-o matrice RGB:
          - 0 (Mort)  -> Alb  [255, 255, 255]
          - 1 (Viu)   -> Albastru închis [20, 50, 150]
          - 2 (Stare specială / foc) -> Roșu [220, 40, 40]

          Transformă matricea în imagine RGB.
    Dacă există agenți (ex: Langton's Ant), le evidențiază poziția cu Magenta.
    """
    h,w=grid.shape
    safe_grid=np.where(grid<0,8,grid)
    img=PALETTE[np.mod(safe_grid, len(PALETTE))].copy()


    if agents:
        for agent in agents:
            #asiguram coordonatele in interiorul grilei
            ay,ax=agent.y%h,agent.x%w
            img[ay,ax]=[255,0,255]

    #np.repeat mareste fiecare celula la dimensiunea "cell_size" x "cell_size" pixeli
    img_scaled=np.repeat(np.repeat(img,cell_size,axis=0),cell_size,axis=1)
    return img_scaled

def diff_to_image(pred_grid:np.ndarray, oracle_grid:np.ndarray, cell_size:int=15)->np.ndarray:
    #harta vizuala de erori: verde=corect, rosu=diferenta intre AI si Oracol
    h,w=pred_grid.shape
    img=np.zeros((h,w,3),dtype=np.uint8)
    same=(pred_grid==oracle_grid)
    img[same]=[40,180,60]
    img[~same]=[220,40,40]
    return np.repeat(np.repeat(img,cell_size,axis=0),cell_size,axis=1)

def prob_map_to_image(prob_map:np.ndarray, state_idx:int=1, cell_size:int=15)->np.ndarray:
    #converteste harta de probabilitati [H,W] intr-o imagine colorata pt reguli stocastice
    p=np.clip(prob_map,0.0,1.0)
    col=PALETTE[state_idx%len(PALETTE)].astype(np.float32)
    if state_idx==0:
        col=np.array([40,40,40],dtype=np.float32)
    bg=np.array([255,255,255],dtype=np.float32)
    img=(bg*(1.0-p[...,None])+col*p[...,None]).astype(np.uint8)
    return np.repeat(np.repeat(img,cell_size,axis=0),cell_size,axis=1)

def reset_ai_cache():
    #sterge rezultatele vechi ai cand schimbam lumea/automatul
    st.session_state.pop("last_ai_answer",None)
    st.session_state.pop("last_bench_df",None)


#stari auxiliare pt custom builder
if "custom_json_text" not in st.session_state:
    st.session_state.custom_json_text=DEFAULT_CUSTOM_JSON
if "custom_clauses" not in st.session_state:
    st.session_state.custom_clauses=[
        {"from_state":1,"to_state":1,"neighbor_state":1,"min_neighbors":2,"max_neighbors":3,"probability":1.0},
        {"from_state":1,"to_state":0,"neighbor_state":None,"min_neighbors":0,"max_neighbors":None,"probability":1.0},
        {"from_state":0,"to_state":1,"neighbor_state":1,"min_neighbors":3,"max_neighbors":3,"probability":1.0},
    ]

#meniul lateral cu parametri si setari
with st.sidebar:
    st.header("⚙️ Setări Simulare")

    #alegerea sursei automatului (predefinit, catalog custom sau incarcat de user)
    sursa_automat=st.radio(
        "Sursa automatului:",
        ["Predefinite","Catalog Custom (cel_ai)","Incarca / Defineste Custom"],
        index=0
    )

    selected_spec=None
    selected_densities=None
    tip_automat="Game of Life"

    if sursa_automat=="Predefinite":
        #alegerea modelului: dropdown/selectbox
        tip_automat=st.selectbox(
            "Alege Automatul Celular:",
            list(SPEC_MAP.keys())
        )
        selected_spec=SPEC_MAP[tip_automat]
    elif sursa_automat=="Catalog Custom (cel_ai)":
        cat_key=st.selectbox("Regula din catalog:",list(CATALOG_RULES.keys()))
        cat_entry=CATALOG_RULES[cat_key]
        selected_spec=cat_entry.spec
        selected_densities=cat_entry.init_densities
        tip_automat=cat_entry.spec.name
        st.caption(f"Stari: {selected_spec.num_states} | Clauze: {len(selected_spec.transitions)} | Stocastic: {selected_spec.is_stochastic}")
    else:
        st.markdown("**Incarca propriul automat (.json)**")
        uploaded_spec=st.file_uploader("Fisier JSON (spec sau salvare):",type=["json"],key="spec_uploader")
        if uploaded_spec is not None:
            try:
                raw_txt=uploaded_spec.getvalue().decode("utf-8")
                parsed_obj=json.loads(raw_txt)
                if isinstance(parsed_obj,dict) and "spec" in parsed_obj:
                    st.session_state.custom_json_text=json.dumps(parsed_obj["spec"],indent=2)
                else:
                    st.session_state.custom_json_text=json.dumps(parsed_obj,indent=2)
                st.success("Fisier JSON citit!")
            except Exception as e:
                st.error(f"JSON invalid: {e}")

        #editor rapid de reguli custom pe clauze
        with st.expander("🛠️ Constructor vizual (CustomRuleSpec)"):
            c_name=st.text_input("Nume automat:",value="Automatul Meu")
            c_states=st.number_input("Nr. stari (2-16):",min_value=2,max_value=16,value=2)
            c_nb=st.selectbox("Vecinatate:",["moore","von_neumann"])
            c_bnd=st.selectbox("Frontiera:",["toroidal","fixed","reflective"])
            c_seed=st.number_input("Seed (pt reguli stocastice):",min_value=0,max_value=999999,value=42)
            st.caption("Adauga o clauza noua (primul match castiga):")
            cl1,cl2=st.columns(2)
            with cl1:
                cf=st.number_input("from_state",min_value=0,max_value=int(c_states)-1,value=0,key="cf")
                use_nb=st.checkbox("Conditie vecini?",value=True,key="c_use_nb")
            with cl2:
                ct=st.number_input("to_state",min_value=0,max_value=int(c_states)-1,value=1,key="ct")
                cprob=st.number_input("probability",min_value=0.0,max_value=1.0,value=1.0,step=0.05,key="cprob")
            max_n_lim=8 if c_nb=="moore" else 4
            if use_nb:
                cn1,cn2,cn3=st.columns(3)
                with cn1:
                    cns=st.number_input("nb_state",min_value=0,max_value=int(c_states)-1,value=1,key="cns")
                with cn2:
                    cmin=st.number_input("min_nb",min_value=0,max_value=max_n_lim,value=3,key="cmin")
                with cn3:
                    cmax=st.number_input("max_nb",min_value=int(cmin),max_value=max_n_lim,value=max(int(cmin),3),key="cmax")
            bc1,bc2=st.columns(2)
            with bc1:
                if st.button("+ Adauga clauza",use_container_width=True):
                    new_cl={"from_state":int(cf),"to_state":int(ct),"probability":float(cprob)}
                    if use_nb:
                        new_cl["neighbor_state"]=int(cns)
                        new_cl["min_neighbors"]=int(cmin)
                        new_cl["max_neighbors"]=int(cmax)
                    st.session_state.custom_clauses.append(new_cl)
            with bc2:
                if st.button("Sterge clauzele",use_container_width=True):
                    st.session_state.custom_clauses=[]
            st.caption(f"Clauze active: {len(st.session_state.custom_clauses)}")
            if st.button("Genereaza JSON din constructor",use_container_width=True):
                built_dict={
                    "kind":"custom",
                    "name":c_name,
                    "num_states":int(c_states),
                    "neighborhood":c_nb,
                    "boundary":c_bnd,
                    "transitions":[{k:v for k,v in cl.items() if v is not None} for cl in st.session_state.custom_clauses],
                    "seed":int(c_seed),
                }
                st.session_state.custom_json_text=json.dumps(built_dict,indent=2)

        st.session_state.custom_json_text=st.text_area(
            "Specificatie JSON (accepta custom, lifelike, generations, langton, forest_fire):",
            value=st.session_state.custom_json_text,
            height=200
        )
        try:
            selected_spec=parse_spec(st.session_state.custom_json_text)
            tip_automat=selected_spec.name
            st.caption(f"Valid: kind={selected_spec.kind} | stari={selected_spec.num_states} | familie AI={rule_family(selected_spec)}")
        except Exception as e:
            st.error(f"Eroare validare spec: {e}")
            selected_spec=None

    #parametrii lumii initiale (slidere)
    grid_size=st.slider("Dimensiunea grilei (NxN)",min_value=10, max_value=100, value=32)
    densitate=st.slider("Densitate celule vii initiale (%)",min_value=0,max_value=100, value=25)

    #optiune pt initializarea grilei (random, preset sau grila custom)
    mod_init=st.selectbox("Initializare grila:",["Random","Preset","Grila custom (text / .npz)"])
    preset_ales="glider"
    custom_init_grid=None
    if mod_init=="Preset":
        preset_ales=st.selectbox("Alege preset:",list_presets())
    elif mod_init=="Grila custom (text / .npz)":
        up_grid=st.file_uploader("Incarca grila (.npz sau .npy):",type=["npz","npy"],key="grid_uploader")
        if up_grid is not None:
            try:
                if up_grid.name.endswith(".npz"):
                    z=np.load(up_grid)
                    custom_init_grid=z["grid"] if "grid" in z.files else z[z.files[0]]
                else:
                    custom_init_grid=np.load(up_grid)
                st.caption(f"Grila incarcata: {custom_init_grid.shape}")
            except Exception as e:
                st.error(f"Eroare fisier grila: {e}")
        else:
            txt_grid=st.text_area("Sau scrie grila (. / # sau cifre cu spatii):",value=".....\n..#..\n...#.\n.###.\n.....",height=100)
            try:
                custom_init_grid=parse_text_grid(txt_grid,allow_wildcard=False)
            except Exception as e:
                st.error(f"Grila invalida: {e}")

    #buton rapid pt aplicarea setarilor/automatului selectat
    if st.button("✅ Aplica Automatul si Lumea",use_container_width=True,disabled=(selected_spec is None)):
        try:
            init_key="preset" if mod_init=="Preset" else "random"
            st.session_state.engine=create_engine_from_spec(
                selected_spec,grid_size,densitate,
                st.session_state.get("store_history_val",True),
                init_mode=init_key,preset_name=preset_ales,
                custom_grid=custom_init_grid,custom_densities=selected_densities
            )
            reset_ai_cache()
            st.rerun()
        except Exception as e:
            st.error(f"Nu am putut initializa motorul: {e}")

    #setarea pentru persistenta memoriei (checkbox)
    store_history=st.checkbox("Salveaza istoricul starilor (store_history)",value=True,key="store_history_val")

    st.divider()

    st.header("🔮 Interogare Oracol (Q1-Q5)")
    st.info(f"Model selectat: {tip_automat}")

    #spatiu pt metrici, actualizarea mai jos
    oracol_q4=st.empty()
    oracol_q2 = st.empty()
    oracol_q5 = st.empty()


#initializare engine in sesiune
if 'engine' not in st.session_state:
    st.session_state.engine=create_initial_engine("Game of Life",grid_size,densitate,store_history)


#preluam starea curenta din motor
current_state=st.session_state.engine.state
grid=current_state.grid
step=current_state.step
active_spec=st.session_state.engine.spec


#interfata principala
st.title("CelLab - Simulator de Automate Celulare")
st.caption(f"Generația: {step} | Model: {active_spec.name} ({active_spec.kind}) | Familie AI: {rule_family(active_spec) or 'nesuportata'}")

#impartim aplicatia in 3 taburi: simulatorul clasic, inferenta AI Q1-Q5 si grafice performanta
tab_sim,tab_ai,tab_perf=st.tabs([
    "🎮 Simulator & Control",
    "🤖 Interogare AI (Q1-Q5) vs Oracol",
    "📊 Performanta & Ireductibilitate"
])

# ==================== TAB 1: SIMULATOR ====================
with tab_sim:
    #imp zona in 2 col: grila (stanga) si controalele (dreapta)
    col_grila,col_controale=st.columns([2,1])

    with col_grila:
        st.subheader("Vizualizare Univers")
        agents_list=getattr(current_state, "agents",None)
        cell_px=max(4,min(18,480//max(grid.shape)))
        rgb_display=grid_to_image(grid,agents=agents_list,cell_size=cell_px)
        st.image(rgb_display,caption=f"Grila {grid.shape[0]}x{grid.shape[1]} la Pasul {step}",clamp=True)

        #legenda culorilor pt starile automatului activ
        leg_parts=[f"{i}={name}" for i,name in enumerate(active_spec.state_names)]
        st.caption("Stari: "+" | ".join(leg_parts))

        with st.expander("📄 Specificatia JSON a automatului activ"):
            st.code(active_spec.model_dump_json(indent=2),language="json")

    with col_controale:
        st.subheader("Panou de control")

        #buton de pas urmator individual
        if st.button("▶ Pasul Urmator (Next Step)", use_container_width=True):
            st.session_state.engine.step()
            st.rerun() #refresh pe ecran cu noile valori


        pasi_avans=st.number_input("Sari N generatii:",min_value=1,max_value=100000,value=10)
        if st.button(f"⏩ Avanseaza {pasi_avans} generatii",use_container_width=True):
            st.session_state.engine.run(int(pasi_avans))
            st.rerun()

        #buton de resetare
        if st.button("🔄 Generare Lume Noua", use_container_width=True):
            spec_to_use=selected_spec if selected_spec is not None else active_spec
            init_key="preset" if mod_init=="Preset" else "random"
            st.session_state.engine=create_engine_from_spec(
                spec_to_use,grid_size,densitate,store_history,
                init_mode=init_key,preset_name=preset_ales,
                custom_grid=custom_init_grid,custom_densities=selected_densities
            )
            reset_ai_cache()
            st.rerun()

        st.divider()
        st.subheader("Persistenta (Salvare/Incarcare)")

        #salvarea starii curente
        save_name=st.text_input("Nume fisier salvare:",value="salvare curenta")
        col_s,col_t=st.columns(2)
        with col_s:
            if st.button("💾 Salveaza Starea", use_container_width=True):
                engine=st.session_state.engine
                save_simulation(engine.state,engine.spec,save_name)
                st.success(f"Salvat cu succes ca  '{save_name}' (.json + .npz)")

        with col_t:
            #incarcarea starii
            if st.button("📂 Incarca Starea", use_container_width=True):
                date_incarcate=load_simulation(save_name)
                if date_incarcate is not None:
                    loaded_state, loaded_spec= date_incarcate
                    st.session_state.engine=SimulationEngine(
                        spec=loaded_spec,
                        initial_state=loaded_state,
                        store_history=store_history
                    )
                    reset_ai_cache()
                    st.success(f"Am incarcat pasul {loaded_state.step}")
                    st.rerun()
                else:
                    st.error("Fisierele specificate nu au fost gasite.")


# ==================== TAB 2: AI Q1-Q5 VS ORACOL ====================
with tab_ai:
    st.subheader("Predictii PyTorch (cel_ai) vs Oracol Exact (cel_core)")
    st.caption(f"Automatul interogat: {active_spec.name} | Stare initiala: pasul {st.session_state.engine.initial_state.step} | Grila: {grid.shape[0]}x{grid.shape[1]}")

    origin_step=st.session_state.engine.initial_state.step

    #selectia intrebarii si parametrii comuni
    qa1,qa2,qa3=st.columns([2,1,1])
    with qa1:
        q_choice=st.selectbox(
            "Alege intrebarea (Q1-Q5):",
            [
                "Q1 - Starea dupa N pasi",
                "Q2 - Cand devine stabil (echilibru)",
                "Q3 - Apare un pattern pana la pasul N?",
                "Q4 - Numarul de celule intr-o stare la pasul N",
                "Q5 - Detectie ciclu (T, L, regim)",
            ]
        )
    q_code=q_choice.split(" ")[0]
    with qa2:
        warmup_k=st.slider("Warmup k (1 = fara simulare):",min_value=1,max_value=4,value=1)
    with qa3:
        if q_code in ("Q1","Q3","Q4"):
            q_n=st.number_input("Pasul tinta N:",min_value=int(origin_step),max_value=1000000,value=int(max(origin_step+10,step)))
            q_max_steps=1024
        else:
            q_max_steps=st.number_input("Limita max_steps:",min_value=16,max_value=4096,value=1024)
            q_n=None

    #parametri specifici pt Q3 (pattern) si Q4 (starea tinta)
    q3_pattern=None
    q4_state_val=1
    if q_code=="Q3":
        pcol1,pcol2=st.columns([1,1])
        with pcol1:
            pat_src=st.radio("Cum definesti pattern-ul P?",["Crop din grila initiala","Text / ASCII (cu -1 wildcard)"],horizontal=True)
            if pat_src=="Crop din grila initiala":
                init_g=st.session_state.engine.initial_state.grid
                p_sz=st.slider("Dimensiune crop:",min_value=2,max_value=min(8,init_g.shape[0],init_g.shape[1]),value=min(4,init_g.shape[0]))
                cy=st.slider("Rand start (y):",min_value=0,max_value=max(0,init_g.shape[0]-p_sz),value=0)
                cx=st.slider("Coloana start (x):",min_value=0,max_value=max(0,init_g.shape[1]-p_sz),value=0)
                q3_pattern=init_g[cy:cy+p_sz,cx:cx+p_sz].copy()
            else:
                pat_txt=st.text_area("Pattern P (ex: 0 1 / 1 0 sau -1 pt wildcard):",value="1 1\n1 1",height=90)
                try:
                    q3_pattern=parse_text_grid(pat_txt,allow_wildcard=True)
                except Exception as e:
                    st.error(f"Pattern invalid: {e}")
        with pcol2:
            if q3_pattern is not None:
                st.caption(f"Previzualizare pattern {q3_pattern.shape}:")
                st.image(grid_to_image(q3_pattern,cell_size=28),clamp=True)

    elif q_code=="Q4":
        state_opts={f"{i} ({nm})":i for i,nm in enumerate(active_spec.state_names)}
        chosen_st_lbl=st.selectbox("Starea numarata (X):",list(state_opts.keys()),index=min(1,len(state_opts)-1))
        q4_state_val=state_opts[chosen_st_lbl]

    #butonul care ruleaza AIAnswerer
    if st.button("🚀 Interogheaza AI si compara cu Oracolul",use_container_width=True,type="primary"):
        if q_code=="Q3" and q3_pattern is None:
            st.error("Defineste un pattern valid pentru Q3.")
        else:
            with st.spinner(f"Rulez modelele PyTorch si Oracolul pentru {q_code}..."):
                try:
                    ai=get_ai(warmup_k)
                    ans=ai.answer(
                        q_code,
                        active_spec,
                        st.session_state.engine.initial_state,
                        n=int(q_n) if q_n is not None else None,
                        max_steps=int(q_max_steps),
                        pattern=q3_pattern,
                        state_value=int(q4_state_val) if q_code=="Q4" else None,
                    )
                    st.session_state.last_ai_answer=ans
                except ImportError:
                    st.error("PyTorch nu este instalat in mediul curent. Ruleaza: pip install -e '.[ai]'")
                except Exception as e:
                    st.error(f"Eroare la inferenta AI: {e}")

    #afisarea rezultatului (AI principal + Oracol side-by-side + verdict + timpi)
    if "last_ai_answer" in st.session_state:
        ans=st.session_state.last_ai_answer
        st.divider()

        #verdict colorat si timpi
        vc1,vc2,vc3=st.columns([2,1,1])
        with vc1:
            if ans.verdict=="correct":
                st.success(f"Verdict ({ans.question}): CORECT")
            elif ans.verdict=="incorrect":
                st.error(f"Verdict ({ans.question}): INCORECT")
            elif ans.verdict==NOT_COMPARABLE:
                st.info(f"Verdict ({ans.question}): {ans.verdict} (regula stocastica)")
            else:
                st.warning(f"Verdict ({ans.question}): {ans.verdict}")
        with vc2:
            st.metric("Timp AI",f"{ans.model_time_s*1000:.1f} ms")
        with vc3:
            st.metric("Timp Oracol",f"{ans.oracle_time_s*1000:.1f} ms")

        ma=ans.model_answer
        oa=ans.oracle_answer
        det=ans.details

        #afisare specifica fiecarei intrebari
        if ans.question=="Q1":
            st.markdown("### Comparatie Side-by-Side: AI vs Oracol")
            cell_px_q1=max(4,min(14,360//max(oa.state.grid.shape)))
            if ma is not None:
                if active_spec.is_stochastic:
                    c1,c2=st.columns(2)
                    with c1:
                        st.markdown("**AI (stare cea mai probabila)**")
                        st.image(grid_to_image(ma.state.grid,ma.state.agents,cell_size=cell_px_q1),caption=f"AI la pasul {ma.step}",clamp=True)
                    with c2:
                        st.markdown("**Oracol (o realizare aleatoare)**")
                        st.image(grid_to_image(oa.state.grid,oa.state.agents,cell_size=cell_px_q1),caption=f"Oracol la pasul {oa.step}",clamp=True)
                    probs=det.get("probabilities")
                    if probs is not None:
                        st.markdown("**Harta de probabilitati pe celule (AI)**")
                        p_st=st.selectbox("Stare pt harta de probabilitati:",list(range(active_spec.num_states)),format_func=lambda s:f"{s} ({active_spec.state_names[s]})",index=min(1,active_spec.num_states-1))
                        pc1,pc2=st.columns([1,1])
                        with pc1:
                            st.image(prob_map_to_image(probs[p_st],state_idx=p_st,cell_size=cell_px_q1),caption=f"P(stare={active_spec.state_names[p_st]})",clamp=True)
                        with pc2:
                            if "nll_of_oracle_state" in det:
                                st.metric("NLL (nats/celula)",f"{det['nll_of_oracle_state']:.4f}")
                            if "expected_counts" in det and "oracle_counts" in det:
                                df_st=pd.DataFrame({
                                    "AI Expected":det["expected_counts"],
                                    "Oracol Realizat":det["oracle_counts"],
                                },index=active_spec.state_names[:len(det["oracle_counts"])])
                                st.bar_chart(df_st)
                else:
                    c1,c2,c3=st.columns(3)
                    with c1:
                        st.markdown("**🤖 AI (Neural Stepper)**")
                        st.image(grid_to_image(ma.state.grid,ma.state.agents,cell_size=cell_px_q1),caption=f"AI la pasul {ma.step}",clamp=True)
                    with c2:
                        st.markdown("**🔮 Oracol (Exact)**")
                        st.image(grid_to_image(oa.state.grid,oa.state.agents,cell_size=cell_px_q1),caption=f"Oracol la pasul {oa.step}",clamp=True)
                    with c3:
                        st.markdown("**Diferente (Verde=OK, Rosu=Eroare)**")
                        st.image(diff_to_image(ma.state.grid,oa.state.grid,cell_size=cell_px_q1),caption=f"Acuratete celule: {det.get('cell_accuracy',0)*100:.2f}%",clamp=True)

                m1,m2,m3,m4=st.columns(4)
                m1.metric("Acuratete celule",f"{det.get('cell_accuracy',0)*100:.2f}%")
                m2.metric("Ciclu prezis (T, L)",f"T={det.get('predicted_T')}, L={det.get('predicted_L')}")
                m3.metric("Pasi rollout AI",f"{det.get('rollout_steps',0)} (N redus={det.get('reduced_n','-')})")
                m4.metric("Nesigur (cap atins)?","Da" if det.get("unsure") else "Nu")
            else:
                st.markdown("**Oracol (AI indisponibil pt acest model)**")
                st.image(grid_to_image(oa.state.grid,oa.state.agents,cell_size=cell_px_q1),caption=f"Oracol la pasul {oa.step}",clamp=True)

        elif ans.question=="Q2":
            c1,c2=st.columns(2)
            ai_txt=("Indisponibil" if ma is None else (f"Stabil la pasul {ma.step}" if ma.reached else "Nu se stabilizeaza"))
            or_txt=(f"Stabil la pasul {oa.step}" if oa.reached else "Nu se stabilizeaza")
            c1.metric("🤖 AI (DynamicsNet + rafinare)",ai_txt)
            c2.metric("🔮 Oracol (Exact)",or_txt)
            if ma is not None:
                d1,d2,d3=st.columns(3)
                d1.metric("Probabilitate stabilitate (p_stable)",f"{det.get('p_stable',0):.3f}")
                d2.metric("Regim prezis (rafinat / brut)",f"{det.get('predicted_regime')} / {det.get('model_regime')}")
                d3.metric("Ciclu verificat pe stepper?","Da" if det.get("cycle_verified") else "Nu")

        elif ans.question=="Q3":
            c1,c2=st.columns(2)
            ai_txt=("Indisponibil" if ma is None else (f"Gasit la pasul {ma.first_step} ({len(ma.positions)} poz.)" if ma.found else "Negasit"))
            or_txt=(f"Gasit la pasul {oa.first_step} ({len(oa.positions)} poz.)" if oa.found else "Negasit")
            c1.metric("🤖 AI (Rollout Matcher)",ai_txt)
            c2.metric("🔮 Oracol (Exact)",or_txt)
            if ma is not None:
                d1,d2=st.columns(2)
                d1.metric("Probabilitate aparitie (p_found)",f"{det.get('p_found',0):.2f}")
                d2.metric("Nesigur (cap atins)?","Da" if det.get("unsure") else "Nu")

        elif ans.question=="Q4":
            c1,c2=st.columns(2)
            c1.metric("🤖 AI (Q1 Pipeline - principal)",f"{ma.count}" if ma is not None else "-")
            c2.metric("🔮 Oracol (Exact)",f"{oa.count}")
            if ma is not None:
                st.markdown("**Comparatie estimatori Q4 (Pipeline vs Gated vs CountsNet vs Oracol)**")
                df_q4=pd.DataFrame({
                    "Numar celule":[
                        det.get("expected_count",0.0),
                        det.get("gated_count",0.0),
                        det.get("counts_net",0.0),
                        float(oa.count),
                    ]
                },index=["AI Q1 Pipeline","AI Gated Mix","AI CountsNet (MLP)","Oracol Exact"])
                qc1,qc2=st.columns([2,1])
                with qc1:
                    st.bar_chart(df_q4)
                with qc2:
                    st.metric("Eroare absoluta",f"{det.get('abs_error',0):.2f} celule")
                    st.metric("Eroare relativa",f"{det.get('rel_error',0)*100:.2f}%")
                    st.metric("Gate (pondere pipeline)",f"{det.get('gate',0):.3f}")

        elif ans.question=="Q5":
            c1,c2=st.columns(2)
            ai_txt=("-" if ma is None else f"{ma.regime} (T={ma.transient_t}, L={ma.period_l})")
            or_txt=f"{oa.regime} (T={oa.transient_t}, L={oa.period_l})"
            c1.metric("🤖 AI (DynamicsNet + rafinare)",ai_txt)
            c2.metric("🔮 Oracol (Exact)",or_txt)
            if ma is not None:
                st.caption(f"Predictie bruta DynamicsNet (inainte de rafinare): {det.get('model_regime')} | T={det.get('model_T')} | L={det.get('model_L')} | Verificat: {det.get('cycle_verified')}")
                rprobs=det.get("regime_probs")
                if rprobs:
                    st.markdown("**Distributia de probabilitate pe regimuri (DynamicsNet)**")
                    st.bar_chart(pd.DataFrame({"Probabilitate":list(rprobs.values())},index=list(rprobs.keys())))

        with st.expander("🔍 Detalii tehnice complete (ans.details)"):
            clean_det={k:v for k,v in det.items() if k!="probabilities"}
            st.json(clean_det)


# ==================== TAB 3: PERFORMANTA & IREDUCTIBILITATE ====================
with tab_perf:
    st.subheader("1. Demonstratie Live: Ireductibilitate Computationala (Pipeline vs JumpNet U-Net vs Oracol)")
    st.caption("Compara acuratetea si timpul de executie pe automatul curent pe masura ce N creste: stepper-ul invatat urmareste pasii exact, pe cand saritura directa (JumpNet U-Net) se degradeaza pe reguli ireductibile.")

    bcol1,bcol2=st.columns([2,1])
    with bcol1:
        steps_str=st.text_input("Lista de pasi N de testat (relativi la starea initiala):",value="1, 2, 4, 8, 16, 32, 64")
    with bcol2:
        bench_warmup=st.slider("Warmup k benchmark:",min_value=1,max_value=4,value=1)

    if st.button("📈 Ruleaza Benchmark Live (AI vs JumpNet vs Oracol)",use_container_width=True):
        try:
            import torch
            n_list=sorted({int(x.strip()) for x in steps_str.split(",") if x.strip() and int(x.strip())>=1})
            fam=rule_family(active_spec)
            ai=get_ai(bench_warmup)
            jump_model,jump_dev=(get_jump_model(fam) if fam is not None else (None,None))
            init_st=st.session_state.engine.initial_state
            origin_b=init_st.step
            frames_b=ai._warmup(active_spec,init_st) if fam is not None else [init_st]
            rows=[]
            prog=st.progress(0.0)
            for idx_n,rel_n in enumerate(n_list):
                ans_n=ai.answer("Q1",active_spec,init_st,n=origin_b+rel_n)
                og=ans_n.oracle_answer.state.grid
                row={
                    "N":rel_n,
                    "AI Pipeline Acc":float((ans_n.model_answer.state.grid==og).mean()) if ans_n.model_answer is not None else np.nan,
                    "Copy Last Acc":float((init_st.grid==og).mean()),
                    "AI Pipeline (ms)":ans_n.model_time_s*1000.0,
                    "Oracol (ms)":ans_n.oracle_time_s*1000.0,
                }
                if jump_model is not None and jump_dev is not None and fam is not None:
                    t0=time.perf_counter()
                    jb=ai.make_batch(active_spec,frames_b,n=rel_n)
                    jb={k:v.to(jump_dev) for k,v in jb.items()}
                    with torch.inference_mode():
                        j_logits,_=jump_model(jb)
                        j_grid=j_logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
                    jt=(time.perf_counter()-t0)*1000.0
                    row["JumpNet U-Net Acc"]=float((j_grid==og).mean())
                    row["JumpNet (ms)"]=jt
                rows.append(row)
                prog.progress((idx_n+1)/len(n_list))
            st.session_state.last_bench_df=pd.DataFrame(rows).set_index("N")
        except ImportError:
            st.error("PyTorch nu este instalat. Ruleaza: pip install -e '.[ai]'")
        except Exception as e:
            st.error(f"Eroare benchmark: {e}")

    if "last_bench_df" in st.session_state:
        bdf=st.session_state.last_bench_df
        gc1,gc2=st.columns(2)
        with gc1:
            st.markdown("**Acuratete pe celula vs N (Ireductibilitate)**")
            acc_cols=[c for c in ["AI Pipeline Acc","JumpNet U-Net Acc","Copy Last Acc"] if c in bdf.columns]
            st.line_chart(bdf[acc_cols])
        with gc2:
            st.markdown("**Timp de executie (ms) vs N**")
            time_cols=[c for c in ["AI Pipeline (ms)","JumpNet (ms)","Oracol (ms)"] if c in bdf.columns]
            st.line_chart(bdf[time_cols])
        st.dataframe(bdf,use_container_width=True)

    st.divider()
    st.subheader("2. Evolutia Populatiei pe Istoricul Simularii Curente")
    hist=st.session_state.engine.history
    if len(hist)>=2:
        pop_rows=[]
        for st_h in hist:
            cnts=np.bincount(st_h.grid.ravel(),minlength=active_spec.num_states)[:active_spec.num_states]
            pop_rows.append({"Pas":st_h.step,**{active_spec.state_names[i]:int(cnts[i]) for i in range(active_spec.num_states)}})
        st.line_chart(pd.DataFrame(pop_rows).set_index("Pas"))
    else:
        st.info("Avanseaza cel putin 1 pas cu store_history activat pentru a vedea curba populatiei.")

    st.divider()
    st.subheader("3. Rapoarte si Grafice Evaluare Lab 11 (reports/lab11/)")
    rep_dir=Path("reports/lab11")
    if rep_dir.exists():
        pngs=sorted(rep_dir.glob("*.png"))
        if pngs:
            for i in range(0,len(pngs),2):
                pcols=st.columns(2)
                for j in range(2):
                    if i+j<len(pngs):
                        pcols[j].image(str(pngs[i+j]),caption=pngs[i+j].name,clamp=True)
        for md_name in ("tables.md","q25.md"):
            md_path=rep_dir/md_name
            if md_path.exists():
                with st.expander(f"📋 Tabel evaluare: {md_name}"):
                    st.markdown(md_path.read_text(encoding="utf-8"))
    else:
        st.info("Folderul reports/lab11 nu a fost gasit in directorul curent.")


#actualizare oracol
try:
    oracle=AutomataOracle(st.session_state.engine)

    #q4:numarare celule active
    res_q4=oracle.count_at(state=1, n=st.session_state.engine.current_step)
    active_count=getattr(res_q4,"count",res_q4)
    oracol_q4.metric(label="Q4:Celule active (starea 1)",value=active_count)

    #q2:verificare stabilitate
    q2_res=oracle.stability(max_steps=100)
    stabil_text=f"Da (la pasul {q2_res.step})" if q2_res.reached else "Nu"
    oracol_q2.markdown(f"**Q2:Stabil?** {stabil_text}")

    #q5: detectie ciclu
    q5_res=oracle.cycle(max_steps=100)
    if q5_res.has_cycle:
        oracol_q5.markdown(f"**Q5: Ciclu detectat!**\nPerioada:{q5_res.period_l}, Transient: {q5_res.transient_t}")
    else:
        regime=getattr(q5_res,"regime","Niciunul")
        oracol_q5.markdown(f"**Q5: Regim:** {regime}")

except Exception as e:
    oracol_q4.write(f"Eroare Oracol: {e}")