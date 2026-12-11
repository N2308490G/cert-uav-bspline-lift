"""CQ40k-v1 common fixed-trajectory CPU evaluator; no optimization, repair, or retiming."""
from __future__ import annotations
import ctypes as ct
import hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.interpolate import BSpline
ORACLE_VERSION="CQ40k-v1.0"
NUMERICAL_CONTRACT={
 "position_tolerance_m":1e-8,"speed_tolerance_m_s":1e-8,"axis_acc_tolerance_m_s2":1e-8,
 "convex_hull_max_depth":15,"data_global_refinement_levels":[11,13,16],
 "initial_data_level_for_every_C":11,"kinematics_grid":4097,"event_base_grid":1601,
 "event_envelope_depth":12,"event_bisection_steps":48,"event_gauss_legendre_nodes":24,"quadrature_max_parameter_width":1/64,
 "data_box_padding_m":1e-10,"threshold_margin_mbps":1e-13,
 "diagnostics_uniform_parameter_points":193,"soft_window_width_mbps":.15,
 "P100_points_uniform_physical_time":100,"fixed_clock_query":True,
 "finite_grid_is_not_continuous_certificate":True
}
PEAKS=np.array([[200.,500.,90.,90.,150.],[600.,500.,90.,90.,150.],[400.,200.,90.,90.,150.]])
NODE_XY=np.array([[200.,200.],[600.,200.],[400.,700.]])
START=np.array([0.,0.,100.]);END=np.array([800.,800.,100.])
GLX,GLW=[np.ascontiguousarray(a) for a in np.polynomial.legendre.leggauss(24)]
QUERY_COUNT=0
NATIVE_QUERY_COUNT=0
def get_query_count():return QUERY_COUNT
def get_native_query_count():return NATIVE_QUERY_COUNT
def terrain_height(xy,peaks=PEAKS,waves=None):
 xy=np.asarray(xy,float);p=np.asarray(peaks,float).reshape(-1,5)
 z=np.sum(p[:,4]*np.exp(-.5*np.sum(((xy[...,None,:]-p[:,:2])/p[:,2:4])**2,axis=-1)),axis=-1)
 if waves is not None:
  for kx,ky,phase,amp,offset in waves:z+=offset+amp*np.sin(kx*xy[...,0]+ky*xy[...,1]+phase)
 return z
NODES=np.column_stack([NODE_XY,terrain_height(NODE_XY)])
def make_scenario(q_mbit,seed=1000,K=3):
 if not isinstance(seed,(int,np.integer)) or not 5000<=seed<=5049:raise ValueError("FORMAL seed outside 5000..5049")
 if K!=3:raise ValueError("Generic scenarios must supply explicit frozen nodes; no implicit map generation")
 return dict(seed=int(seed),nodes=NODES.tolist(),demands=[float(q_mbit)]*3,thresholds=[1.]*3,
             peaks=PEAKS.tolist(),nfz=[],waves=[],los_logit_shift=[0.]*3,shadow_db=[0.]*3,
             tmax=500.,q_mbit=float(q_mbit),K=3,height_protocol="Eq65_exact",start=START.tolist(),end=END.tolist())
def clamped(n,degree):
 return np.r_[np.zeros(degree),np.linspace(0.,1.,n-degree+1),np.ones(degree)]
@lru_cache(None)
def mapping(m,b):
 sg=BSpline(clamped(m,3),np.eye(m),3,extrapolate=False);tm=BSpline(clamped(b,2),np.eye(b),2,extrapolate=False)
 cuts=np.unique(np.r_[sg.t,tm.t]);cuts=cuts[np.r_[True,np.diff(cuts)>4e-15]]
 a,z=cuts[:-1],cuts[1:];du=(z-a)[:,None]
 g=np.stack([sg(a),sg(a)+du*sg(a,nu=1)/3,sg(z)-du*sg(z,nu=1)/3,sg(z)],axis=1)
 w=np.stack([tm(a),tm(a)+du*tm(a,nu=1)/2,tm(z)],axis=1)
 if w.min() < -1e-13:raise ArithmeticError("Extracted clock basis became negative")
 w=np.maximum(w,0.);mass=(du*w.mean(axis=1)).sum(axis=0)
 return tuple(np.ascontiguousarray(x,dtype=float) for x in (cuts,g,w,mass))
def _matrix(x,n):
 a=np.ascontiguousarray(x,dtype=np.float64)
 if a.size==0:return np.empty((0,n),dtype=np.float64)
 if a.ndim!=2 or a.shape[1]!=n or not np.isfinite(a).all():raise ValueError(f"Expected finite n x {n}")
 return a
def _vector(x,n,default):
 a=np.array(np.broadcast_to(default if x is None else x,(n,)),dtype=np.float64,order="C",copy=True)
 if not np.isfinite(a).all():raise ValueError("Nonfinite per-node vector")
 return a
D=ct.c_double;I=ct.c_int;P=ct.POINTER(D);IP=ct.POINTER(I);U=ct.POINTER(ct.c_uint64)
LIB=ct.CDLL(str(Path(__file__).resolve().parents[1]/"native/libcq_physics.so"))
_Q=LIB.cq_query
_Q.argtypes=[I,IP,P,P,P,I,P,P,P,I,P,I,P,I,P,P,P,D,I,P,P,I,P,P,P,P,U]
_Q.restype=I
def _ptr(x):return x.ctypes.data_as(P)
def query(geometry_m,timing,representation,scenario,mode,*,include_profiles=False):
 """One complete immutable geometry+clock query; caller owns all budget accounting."""
 global QUERY_COUNT,NATIVE_QUERY_COUNT
 QUERY_COUNT+=1
 if not isinstance(scenario,dict):raise TypeError("Scenario must be a frozen dictionary")
 seed=scenario.get("seed")
 if not isinstance(seed,(int,np.integer)) or not 5000<=seed<=5049:raise ValueError("FORMAL Wave 4 seeds 5000..5049 only")
 if mode not in ("P100","C4097"):raise ValueError("Unknown query mode")
 if representation not in ("global_bezier","a6"):raise ValueError("Unknown curve representation")
 cp=_matrix(geometry_m,3);nodes=_matrix(scenario["nodes"],3);k=len(nodes)
 if not 4<=len(cp)<=45 or not 1<=k<=30:raise ValueError("Unsupported control/node count")
 if not np.array_equal(cp[0],START) or not np.array_equal(cp[-1],END):raise ValueError("Trajectory endpoints must exactly equal frozen START/END")
 if "start" in scenario and not np.array_equal(scenario["start"],START):raise ValueError("Start mismatch")
 if "end" in scenario and not np.array_equal(scenario["end"],END):raise ValueError("End mismatch")
 demand=_vector(scenario["demands"],k,0);th=_vector(scenario.get("thresholds"),k,1)
 peaks=_matrix(scenario.get("peaks",PEAKS),5);nfz=_matrix(scenario.get("nfz",[]),3);waves=_matrix(scenario.get("waves",[]),5)
 shifts=_vector(scenario.get("los_logit_shift"),k,0);gains=np.ascontiguousarray(10**(_vector(scenario.get("shadow_db"),k,0)/10))
 tmax=float(scenario.get("tmax",500.))
 if np.any(demand<0) or np.any(th<=0) or np.any(peaks[:,2:4]<=0) or np.any(nfz[:,2]<=0) or not np.isfinite(gains).all() or not 0<tmax<np.inf:raise ValueError("Invalid environment")
 if representation=="global_bezier":
  clock=float(timing)
  if not np.isfinite(clock):raise ValueError("Finite scalar fixed clock required")
  if clock<=0:return {"oracle_version":ORACLE_VERSION,"mode":mode,"representation":representation,"duration_s":clock,"energy_j":float("inf"),"flight_j":float("inf"),"comm_j":0.,"violation":float("inf"),"geometry_violation":0.,"geometric_violation":0.,"constraint_sums":[float("inf")]*6,"constraint_data_unit":"bit","feasible":False,"hard_feasible":False,"certified":False,"cert_status":"undefined_nonpositive_duration","numerical_failure":True,"failure_reason":"nonpositive_duration","node_mbit":[0.]*k,"diagnostics193":{},"internal_work":{},"valid_physical_evaluation":False,"calls":1}
  cuts=np.array([0.,1.]);degrees=np.array([len(cp)-1],np.int32);cps=cp.ravel()
  tcs=np.full((1,3),clock);wb=np.ones((1,3,1));mass=np.array([1.]);coeff=np.array([clock]);basis=np.ones((193,1))
 else:
  b=min(12,k+4);coeff=np.ascontiguousarray(timing,dtype=float)
  if coeff.shape!=(b,) or np.any(coeff<=0) or not np.isfinite(coeff).all():raise ValueError("Positive complete clock coefficient vector required")
  cuts,G,wb,mass=mapping(len(cp),b);cps=np.ascontiguousarray(G@cp).ravel();tcs=np.ascontiguousarray(wb@coeff)
  degrees=np.full(len(cuts)-1,3,np.int32);basis=BSpline(clamped(b,2),np.eye(b),2)(np.linspace(0,1,193))
 b=len(coeff);out=np.empty(17+7*k);diag=np.empty((193,12+2*k));cb=np.zeros((4,k,b));counts=np.zeros(9,np.uint64)
 NATIVE_QUERY_COUNT+=1
 rc=_Q(len(degrees),degrees.ctypes.data_as(IP),_ptr(cuts),_ptr(cps),_ptr(tcs),k,_ptr(nodes),_ptr(th),_ptr(demand),
        len(peaks),_ptr(peaks),len(nfz),_ptr(nfz),len(waves),_ptr(waves),_ptr(shifts),_ptr(gains),tmax,mode=="C4097",
        _ptr(GLX),_ptr(GLW),b,_ptr(wb),_ptr(out),_ptr(diag),_ptr(cb),counts.ctypes.data_as(U))
 if rc:raise RuntimeError("Native CQ physics failed")
 duration,flight,comm,violation,status,vmax=out[:6];acc=out[6:9];data,active,peak,angles,lower,upper,soft=out[12:12+7*k].reshape(7,k)
 if not np.isfinite(out).all() or not np.isfinite(diag).all():raise ArithmeticError("Nonfinite physical result")
 status={0:"sample_violation",1:"discrete_pass",2:"certified",3:"geometry_unresolved",4:"data_unresolved"}[int(status)]
 qw=np.ones(193)/192;qw[[0,-1]]*=.5
 hard=(diag[:,12:12+k]>=th).sum(axis=1)
 flight_slope=diag[:,10]-5*hard
 sampled_active_coeff=np.einsum("i,ib,ik->kb",qw,basis,(diag[:,12:12+k]>=th).astype(float))
 active_coeff=cb[3] if mode=="C4097" else sampled_active_coeff
 gradient=basis.T@(qw*flight_slope)+5*active_coeff.sum(axis=0)
 diagnostic={
  "points":193,"parameter_grid_sha256":hashlib.sha256(np.linspace(0.,1.,193).tobytes()).hexdigest(),
  "time_mass":mass.tolist(),"energy_gradient_coeff":gradient.tolist(),"log_gradient":(gradient*coeff).tolist(),
  "soft_node_mbit":soft.tolist(),"soft_normalized_deficit":(np.maximum(demand-soft,0)/np.maximum(demand,1)).tolist(),
  "peak_rate_mbps_193":diag[:,12:12+k].max(axis=0).tolist(),
  "event_active_coeff":active_coeff.tolist() if mode=="C4097" else None,
  "sampled_active_coeff_193":sampled_active_coeff.tolist(),
  "event_signature":[((np.flatnonzero(np.diff((diag[:,12+j]>=th[j]).astype(np.int8)))+1)//10).tolist() for j in range(k)],
  "node_data_event_coeff":cb[0].tolist() if mode=="C4097" else None,
  "node_data_lower_coeff":cb[1].tolist() if mode=="C4097" else None,
  "node_data_upper_coeff":cb[2].tolist() if mode=="C4097" else None,
  "coefficient_basis_dimension":b,
  "gradient_clock_is_fixed":True,
  "uniform_scaling_kinematic_lower_s":float(duration*max(vmax/30,np.sqrt(max(acc)/2))),
  "density_min_s":float(diag[:,2].min()),"density_max_s":float(diag[:,2].max()),
  "data_coefficients_available":mode=="C4097"
 }
 if include_profiles:
  diagnostic["profile_columns"]=["u","t_s","tau_s","horizontal_speed_m_s","speed_m_s","vz_m_s","ax_m_s2","ay_m_s2","az_m_s2","flight_power_w","energy_density_gradient","tau_prime_s"]+[f"rate_node{k}" for k in range(k)]+[f"soft_rate_node{k}" for k in range(k)]
  diagnostic["profiles"]=diag.tolist()
 work=dict(zip(["position_values","derivative_values","channel_values","channel_bounds","convex_hull_nodes","data_bound_nodes","event_envelope_nodes","bisection_steps","diagnostic_points"],map(int,counts)))
 return {
  "oracle_version":ORACLE_VERSION,"mode":mode,"representation":representation,"duration_s":float(duration),
  "energy_j":float(flight+comm),"flight_j":float(flight),"comm_j":float(comm),
  "violation":float(violation),"geometry_violation":float(out[11]),"geometric_violation":float(out[11]),"feasible":status in ("discrete_pass","certified"),
  "certified":status=="certified","cert_status":status,"max_speed_m_s":float(vmax),
  "max_axis_acc_m_s2":acc.tolist(),"min_clearance_m":float(out[9]),"root_uncertain_width_sum":float(out[10]),
  "node_mbit":data.tolist(),"data_mbit":data.tolist(),"rates_mbps":(data/duration).tolist(),
  "peak_rates_mbps":peak.tolist(),"peak_angles_deg":angles.tolist(),"active_fraction":(active/duration).tolist(),
  "certified_lower_mbit":lower.tolist() if mode=="C4097" else None,
  "certified_upper_mbit":upper.tolist() if mode=="C4097" else None,
  "constraint_sums":[*out[12+7*k:].tolist(),float(np.maximum(demand-data,0).sum()*1e6)],"constraint_data_unit":"bit","hard_feasible":status in ("discrete_pass","certified"),"numerical_failure":False,"valid_physical_evaluation":True,
  "time_coefficients_s":coeff.tolist(),"calls":1,"diagnostics193":diagnostic,"internal_work":work,
  "numerical_contract":NUMERICAL_CONTRACT
 }
