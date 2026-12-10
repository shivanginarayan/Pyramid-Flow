"""Frozen reference numbers from the already-completed PF experiment."""
PF_REFERENCE={
 'n_test':159,
 'noisy_normalized_logmel_mse':2.761666,
 'pf_normalized_logmel_mse':0.471999,
 'relative_mse_reduction_pct':82.9,
 'improved_samples':159,
 'by_snr':{
   '-6':{'noisy':4.126836,'pf':0.768381},
   '0':{'noisy':2.719250,'pf':0.404613},
   '+6':{'noisy':1.562248,'pf':0.268723}},
 'by_state':{
   'broken':{'noisy':0.867638,'pf':0.223831},
   'good':{'noisy':1.553308,'pf':0.370756},
   'heavyload':{'noisy':5.835014,'pf':0.823949}},
 'by_noise':{
   'air_compressor':{'noisy':2.629203,'pf':0.584714},
   'drill':{'noisy':2.646423,'pf':0.387513},
   'grinder':{'noisy':3.437948,'pf':0.477086},
   'jackhammer':{'noisy':2.028490,'pf':0.405217},
   'saw':{'noisy':2.980538,'pf':0.495526}},
}
if __name__=='__main__':
    import pprint; pprint.pp(PF_REFERENCE)
