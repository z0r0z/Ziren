//! Host values of the step-4 program's input ([`super::zk_rec::ZkRecInputVariable`]).
//! Plumbing only: the whole-proof circuit (step 1) replaces the flat `proof`
//! with the typed zk shard proof.

use p3_koala_bear::KoalaBear;
use zkm_recursion_compiler::ir::{Builder, Felt};
use zkm_recursion_core::air::RECURSIVE_PROOF_NUM_PV_ELTS;
use zkm_recursion_core::DIGEST_SIZE;

use super::zk_rec::ZkRecInputVariable;
use crate::witness::{WitnessWriter, Witnessable};
use crate::CircuitConfig;

pub struct ZkRecInputValues {
    pub vk_digest: [KoalaBear; DIGEST_SIZE],
    pub public_values: [KoalaBear; RECURSIVE_PROOF_NUM_PV_ELTS],
    pub proof: Vec<KoalaBear>,
}

impl<C: CircuitConfig<F = KoalaBear>> Witnessable<C> for ZkRecInputValues
{
    type WitnessVariable = ZkRecInputVariable<C>;
    fn read(&self, builder: &mut Builder<C>) -> Self::WitnessVariable {
        ZkRecInputVariable {
            vk_digest: self.vk_digest.read(builder),
            public_values: self.public_values.read(builder),
            proof: self.proof.read(builder),
        }
    }
    fn write(&self, witness: &mut impl WitnessWriter<C>) {
        self.vk_digest.write(witness);
        self.public_values.write(witness);
        self.proof.write(witness);
    }
}
