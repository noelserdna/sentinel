//! ModelRegistry: a shared on-ledger registry of TinyModels.
//!
//! Anyone publishes a TM01 model once; it is stored under its `model_id` (Blake2b-256 of the bytes) and never changes,
//! so a caller that pins a `model_id` always gets the same model. Any component scores feature vectors with it in the
//! same transaction (`score`, a synchronous call between components). The operator charges a fee per call with
//! Radix's native component royalties: the royalty is paid from the fee of whichever transaction calls `score`, and
//! the owner claims the accumulated XRD (CLAIM_COMPONENT_ROYALTIES). Integer arithmetic only: the score of a model is
//! identical on any machine and in any contract.
use scrypto::prelude::*;
use tinymodel::Model;

#[derive(ScryptoSbor, ScryptoEvent)]
pub struct ModelPublished {
    pub model_id: Hash,
    pub bytes: u32,
    pub in_dim: u32,
    pub name: String,
}

#[blueprint]
#[events(ModelPublished)]
mod model_registry {
    enable_method_auth! {
        methods {
            publish => PUBLIC;
            score => PUBLIC;
            get_model => PUBLIC;
        }
    }

    struct ModelRegistry {
        models: KeyValueStore<Hash, Vec<u8>>,
        count: u64,
    }

    impl ModelRegistry {
        /// `score_fee`: royalty in XRD per `score` call, updatable by the owner (royalty roles default to the owner).
        pub fn instantiate(owner: AccessRule, score_fee: Decimal) -> Global<ModelRegistry> {
            Self { models: KeyValueStore::new(), count: 0 }
                .instantiate()
                .prepare_to_globalize(OwnerRole::Fixed(owner))
                .enable_component_royalties(component_royalties! {
                    init {
                        publish => Free, locked;
                        score => RoyaltyAmount::Xrd(score_fee), updatable;
                        get_model => Free, locked;
                    }
                })
                .globalize()
        }

        /// Store a model (the caller pays its storage). Idempotent: publishing the same bytes again returns the same id.
        pub fn publish(&mut self, model: Vec<u8>, name: String) -> Hash {
            let in_dim = Model::parse(&model).expect("invalid TM01 model").in_dim as u32;
            let model_id = CryptoUtils::blake2b_256_hash(&model);
            if self.models.get(&model_id).is_none() {
                let bytes = model.len() as u32;
                self.models.insert(model_id, model);
                self.count += 1;
                Runtime::emit_event(ModelPublished { model_id, bytes, in_dim, name });
            }
            model_id
        }

        /// Score a feature vector with a published model: the integer output of the model (Q12).
        pub fn score(&self, model_id: Hash, features: Vec<i64>) -> i32 {
            let m = self.models.get(&model_id).expect("unknown model");
            let model = Model::parse(&m).unwrap();
            assert!(features.len() == model.in_dim, "wrong number of features");
            model.score(&features)
        }

        pub fn get_model(&self, model_id: Hash) -> Option<Vec<u8>> {
            self.models.get(&model_id).map(|m| m.clone())
        }
    }
}
