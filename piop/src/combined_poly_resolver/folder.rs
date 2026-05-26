use crypto_primitives::PrimeField;
use zinc_uair::{ConstraintBuilder, ConstraintRing, ideal::ImpossibleIdeal};

/// There are several situations where we need to
/// compute an RLC `u_0 + \alpha * u_1 + ... + \alpha ^ k * u_k`,
/// where `u_0,...,u_k` are field evaluations of
/// the constraint polynomials of a UAIR on certain values:
/// $$
/// u_0 = f_0(r_0,...,r_n)
/// ...
/// u_k = f_k(r_0,...,r_n)
/// $$
/// This situation happens twice: in the combined poly resolver
/// prover when we instantiate the sumcheck and batch together
/// all the evaluation claims for the combined polynomial MLEs;
/// and, secondly, in the combined poly resolver verifier where
/// check correctness of the resulting sumcheck claim.
///
/// This constraint builder handles those situations.
/// It's `Expr` associated type is the field `F`, so once
/// an `assert_*` method is called it adds it to the RLC
/// with the next power of the challenge `\alpha`.
pub struct ConstraintFolder<'a, F: PrimeField> {
    /// A reference to precomputed powers of the challenge.
    challenge_powers: &'a [F],
    /// Optional typed ring filter for dual-prime constraint folding.
    active_ring: Option<ConstraintRing>,
    /// Index of the current constraint,
    /// and therefore the current power of the challenge.
    current_constraint: usize,
    /// The RLC computed so far.
    pub folded_constraints: F,
}

impl<'a, F: PrimeField> ConstraintFolder<'a, F> {
    pub fn new(challenge_powers: &'a [F], zero: &F) -> Self {
        Self {
            challenge_powers,
            active_ring: None,
            current_constraint: 0,
            folded_constraints: zero.clone(),
        }
    }

    pub fn new_with_tag_filter(
        challenge_powers: &'a [F],
        zero: &F,
        active_ring: ConstraintRing,
    ) -> Self {
        Self {
            challenge_powers,
            active_ring: Some(active_ring),
            current_constraint: 0,
            folded_constraints: zero.clone(),
        }
    }

    #[allow(clippy::arithmetic_side_effects)]
    fn fold_constraint(&mut self, expr: F) {
        self.folded_constraints += expr * &self.challenge_powers[self.current_constraint];
        self.current_constraint += 1;
    }

    fn skip_constraint(&mut self) {
        self.current_constraint += 1;
    }
}

impl<'a, F: PrimeField> ConstraintBuilder for ConstraintFolder<'a, F> {
    type Expr = F;

    type Ideal = ImpossibleIdeal;

    #[inline(always)]
    fn assert_in_ideal(&mut self, expr: Self::Expr, _ideal: &Self::Ideal) {
        match self.active_ring {
            None | Some(ConstraintRing::Z) => self.fold_constraint(expr),
            Some(ConstraintRing::Fp) => self.skip_constraint(),
        }
    }

    #[inline(always)]
    fn assert_in_ideal_typed(
        &mut self,
        expr: Self::Expr,
        _ideal: &Self::Ideal,
        ring: ConstraintRing,
    ) {
        match self.active_ring {
            None => self.fold_constraint(expr),
            Some(active_ring) if active_ring == ring => self.fold_constraint(expr),
            Some(_) => self.skip_constraint(),
        }
    }

    #[inline(always)]
    fn assert_zero(&mut self, expr: Self::Expr) {
        if self.active_ring.is_none() {
            self.fold_constraint(expr);
        } else {
            self.skip_constraint();
        }
    }

    #[inline(always)]
    fn is_active_for(&self, ring: ConstraintRing) -> bool {
        self.active_ring.is_none_or(|active_ring| active_ring == ring)
    }

    #[inline(always)]
    fn is_active_for_zero_ideal(&self) -> bool {
        self.active_ring.is_none()
    }
}
