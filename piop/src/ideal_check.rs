//! Ideal-check subprotocol.
mod batched_ideal_check;
mod combined_poly_builder;
mod structs;

pub use structs::*;

use crate::projections::{ColumnMajorTrace, RowMajorTrace, column_major_to_row_major};
use batched_ideal_check::*;
use crypto_primitives::PrimeField;
use num_traits::ConstZero;
use std::collections::HashMap;
use thiserror::Error;
use zinc_poly::{
    EvaluationError, univariate::dynamic::over_field::DynamicPolynomialF,
    utils::ArithErrors as PolyArithErrors,
};
use zinc_transcript::traits::{ConstTranscribable, Transcript};
use zinc_uair::{
    ConstraintRing,
    Uair,
    degree_counter::count_constraint_degrees,
    ideal::{Ideal, IdealCheck},
    ideal_collector::{IdealOrZero, collect_ideals},
};
use zinc_utils::inner_transparent_field::InnerTransparentField;

/// Ideal-check subprotocol.
pub trait IdealCheckProtocol: Uair {
    /// Prover using MLE-first evaluation (column-indexed trace).
    ///
    /// Routes each constraint through the most efficient evaluation path:
    /// - Linear constraints with non-zero ideals are batched through
    ///   [`evaluate_combined_polynomials`], which evaluates trace column MLEs
    ///   at the challenge point and then applies the constraints to the
    ///   evaluated values.
    /// - Non-linear constraints with non-zero ideals fall back to the row-major
    ///   [`evaluate_for_constraints`] path; the trace is transposed on demand
    ///   via [`column_major_to_row_major`].
    /// - Constraints with zero ideals are short-circuited to zero (their
    ///   combined polynomial value is zero by construction for an honest
    ///   prover).
    ///
    /// # Parameters
    /// - `transcript`: the Fiat-Shamir transcript.
    /// - `trace_matrix`: input trace for the UAIR `U` projected to
    ///   `DynamicPolynomialF<F>`, column-indexed: `trace_matrix[col][row]`.
    /// - `projected_scalars`: UAIR scalars projected to
    ///   `DynamicPolynomialF<F>`.
    /// - `num_constraints`: number of constraints this UAIR encodes.
    /// - `num_vars`: number of variables in trace MLEs.
    /// - `field_cfg`: random field configuration sampled on the previous steps
    ///   of the overall protocol.
    #[allow(clippy::type_complexity)]
    fn prove_mle_first<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &ColumnMajorTrace<F>,
        projected_scalars: &HashMap<Self::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, Self::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable;

    /// Prover for any UAIR using combined polynomial construction.
    ///
    /// Uses row-indexed (transposed) trace for efficient row-by-row
    /// combined polynomial construction.
    ///
    /// # Parameters
    /// - `transcript`: the Fiat-Shamir transcript.
    /// - `trace_matrix`: input trace for the UAIR `U` projected to
    ///   `DynamicPolynomialF<F>`, row-indexed: `trace_matrix[row][col]`.
    /// - `projected_scalars`: UAIR scalars projected to
    ///   `DynamicPolynomialF<F>`.
    /// - `num_constraints`: number of constraints this UAIR encodes.
    /// - `num_vars`: number of variables in trace MLEs.
    /// - `field_cfg`: random field configuration sampled on the previous steps
    ///   of the overall protocol.
    #[allow(clippy::type_complexity)]
    fn prove_combined<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &RowMajorTrace<F>,
        projected_scalars: &HashMap<Self::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, Self::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable;

    /// The verifier part of the ideal-check subprotocol.
    ///
    /// The verifier samples a random field element
    /// the same way the prover sampled a random field
    /// element for projecting coefficients but disregards it
    /// as the verifier does not need to project anything.
    /// Then it computes the ideals encoded by the UAIR `U`,
    /// samples a random evaluation point and receives
    /// the evaluations of the combined polynomials sent by the prover
    /// and checks they belong to the corresponding ideals defined
    /// by the UAIR `U`.
    ///
    /// # Parameters
    /// - `transcript`: the Fiat-Shamir transcript.
    /// - `proof`: a purported proof produced by the prover.
    /// - `num_constraints`: the number of constraints the UAIR `U` encodes.
    /// - `num_vars`: the number of variables the trace row MLEs have.
    /// - `ideal_over_f_from_ref`: since the UAIR `U` is not aware of the field
    ///   the ideal check is operating on it defines ideals over the ring
    ///   `IcTypes::Witness`. `ideal_over_f_from_ref` allows to convert the
    ///   ideals over `IcTypes::Witness` into ideals over the field
    ///   `IcTypes::F`. Think of this as a projection for ideals.
    /// - `field_cfg`: random field configuration sampled on the previous steps
    ///   of the overall protocol.
    #[allow(clippy::type_complexity)]
    fn verify_as_subprotocol<F, IdealOverF, IdealOverFFromRef>(
        transcript: &mut impl Transcript,
        proof: Proof<F>,
        num_constraints: usize,
        num_vars: usize,
        ideal_over_f_from_ref: IdealOverFFromRef,
        field_cfg: &F::Config,
    ) -> Result<VerifierSubclaim<F>, IdealCheckError<F, IdealOverF>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
        IdealOverF: Ideal + IdealCheck<DynamicPolynomialF<F>>,
        IdealOverFFromRef: Fn(&IdealOrZero<Self::Ideal>) -> IdealOverF;

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_mle_first_typed<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &ColumnMajorTrace<F>,
        projected_scalars: &HashMap<Self::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, Self::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable;

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_combined_typed<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &RowMajorTrace<F>,
        projected_scalars: &HashMap<Self::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, Self::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable;

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn verify_as_subprotocol_typed<F, IdealOverF, IdealOverFFromRef>(
        transcript: &mut impl Transcript,
        proof: Proof<F>,
        num_constraints: usize,
        num_vars: usize,
        ideal_over_f_from_ref: IdealOverFFromRef,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<VerifierSubclaim<F>, IdealCheckError<F, IdealOverF>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
        IdealOverF: Ideal + IdealCheck<DynamicPolynomialF<F>>,
        IdealOverFFromRef: Fn(&IdealOrZero<Self::Ideal>) -> IdealOverF;
}

impl<U> IdealCheckProtocol for U
where
    U: Uair,
{
    #[allow(clippy::type_complexity)]
    fn prove_mle_first<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &ColumnMajorTrace<F>,
        projected_scalars: &HashMap<U::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, U::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
    {
        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        // Classify constraints to drive dispatch below:
        // * Linear non-zero-ideal goes through the column-major MLE-first path
        // * Linear zero-ideal constraints need no tracking — their value is zero by
        //   construction.
        // * Non-linear non-zero-ideal goes through the row-major fallback
        // * Non-linear zero-ideal entries are zeroed afterwards.
        let ideal_collector = collect_ideals::<U>(num_constraints);
        let degrees = count_constraint_degrees::<U>();

        let mut has_linear_nonzero: bool = false;
        let mut nonlinear_zero: Vec<usize> = Vec::new();
        let mut nonlinear_nonzero: Vec<usize> = Vec::new();
        for (idx, ideal) in ideal_collector.ideals.iter().enumerate() {
            if degrees[idx] <= 1 {
                has_linear_nonzero |= !ideal.is_zero_ideal();
            } else if ideal.is_zero_ideal() {
                nonlinear_zero.push(idx);
            } else {
                nonlinear_nonzero.push(idx);
            }
        }

        // When any linear non-zero-ideal constraint exists, run
        // `evaluate_combined_polynomials` once: all linear entries (zero or not) come
        // out correct.
        // Non-linear entries are garbage and get replaced below.
        let mut combined_mle_values: Vec<DynamicPolynomialF<F>> = if has_linear_nonzero {
            let mut res = combined_poly_builder::evaluate_combined_polynomials::<_, U>(
                trace_matrix,
                projected_scalars,
                num_constraints,
                &evaluation_point,
                field_cfg,
            )?;

            // Scrub garbage left by `evaluate_combined_polynomials` at non-linear
            // zero-ideal indices.
            for &i in &nonlinear_zero {
                res[i] = DynamicPolynomialF::ZERO;
            }

            res
        } else {
            vec![DynamicPolynomialF::ZERO; num_constraints]
        };

        if !nonlinear_nonzero.is_empty() {
            // `evaluate_for_constraints` works with row-major traces, so we have to
            // transpose here.
            // TODO(alex): Can/should we avoid the transposition?
            let row_major = column_major_to_row_major(trace_matrix);
            let values = combined_poly_builder::evaluate_for_constraints::<_, U>(
                &row_major,
                projected_scalars,
                num_constraints,
                field_cfg,
                &nonlinear_nonzero,
                &evaluation_point,
            )?;
            for (&i, v) in nonlinear_nonzero.iter().zip(values) {
                combined_mle_values[i] = v;
            }
        }

        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];

        combined_mle_values.iter().for_each(|combined_mle_value| {
            transcript
                .absorb_random_field_slice(&combined_mle_value.coeffs, &mut transcription_buf);
        });

        Ok((
            Proof {
                combined_mle_values,
            },
            ProverState { evaluation_point },
        ))
    }

    #[allow(clippy::type_complexity)]
    fn prove_combined<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &RowMajorTrace<F>,
        projected_scalars: &HashMap<U::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, U::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
    {
        // Collect ideals to identify assert_zero constraints whose
        // combined polynomial is zero by construction (for honest provers).
        let ideal_collector = collect_ideals::<U>(num_constraints);
        let non_zero_indices: Vec<usize> = ideal_collector
            .ideals
            .iter()
            .enumerate()
            .filter(|(_, i)| !i.is_zero_ideal())
            .map(|(idx, _)| idx)
            .collect();

        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        let mut combined_mle_values = vec![DynamicPolynomialF::ZERO; num_constraints];
        if !non_zero_indices.is_empty() {
            let computed = combined_poly_builder::evaluate_for_constraints::<_, U>(
                trace_matrix,
                projected_scalars,
                num_constraints,
                field_cfg,
                &non_zero_indices,
                &evaluation_point,
            )?;

            for (&ci, val) in non_zero_indices.iter().zip(computed) {
                combined_mle_values[ci] = val;
            }
        };

        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];

        combined_mle_values.iter().for_each(|combined_mle_value| {
            transcript
                .absorb_random_field_slice(&combined_mle_value.coeffs, &mut transcription_buf);
        });

        Ok((
            Proof {
                combined_mle_values,
            },
            ProverState { evaluation_point },
        ))
    }

    fn verify_as_subprotocol<F, IdealOverF, IdealOverFFromRef>(
        transcript: &mut impl Transcript,
        proof: Proof<F>,
        num_constraints: usize,
        num_vars: usize,
        ideal_over_f_from_ref: IdealOverFFromRef,
        field_cfg: &F::Config,
    ) -> Result<VerifierSubclaim<F>, IdealCheckError<F, IdealOverF>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
        IdealOverF: Ideal + IdealCheck<DynamicPolynomialF<F>>,
        IdealOverFFromRef: Fn(&IdealOrZero<U::Ideal>) -> IdealOverF,
    {
        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];

        let combined_mle_values = proof.combined_mle_values;

        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        for mle_value in &combined_mle_values {
            transcript.absorb_random_field_slice(&mle_value.coeffs, &mut transcription_buf);
        }

        let ideal_collector = collect_ideals::<U>(num_constraints);

        // Only check non-trivial ideals. For assert_zero constraints
        // the ideal is the zero ideal and the combined polynomial
        // value is zero by construction; the sumcheck that follows
        // verifies consistency of the claimed evaluations with the
        // actual trace.
        let (non_trivial_ideals, non_trivial_values): (Vec<_>, Vec<_>) = ideal_collector
            .ideals
            .iter()
            .zip(combined_mle_values.iter())
            .filter(|(ideal, _)| !ideal.is_zero_ideal())
            .map(|(ideal, value)| (ideal_over_f_from_ref(ideal), value.clone()))
            .unzip();

        batched_ideal_check(&non_trivial_ideals, &non_trivial_values)?;

        Ok(VerifierSubclaim {
            evaluation_point,
            values: combined_mle_values,
        })
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_mle_first_typed<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &ColumnMajorTrace<F>,
        projected_scalars: &HashMap<U::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, U::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
    {
        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        let ideal_collector = collect_ideals::<U>(num_constraints);
        let degrees = count_constraint_degrees::<U>();

        let mut linear_on_tag: Vec<usize> = Vec::new();
        let mut nonlinear_on_tag: Vec<usize> = Vec::new();
        for (idx, (ideal, tag)) in ideal_collector
            .ideals
            .iter()
            .zip(ideal_collector.tags.iter())
            .enumerate()
        {
            if *tag != tag_filter || ideal.is_zero_ideal() {
                continue;
            }
            if degrees[idx] <= 1 {
                linear_on_tag.push(idx);
            } else {
                nonlinear_on_tag.push(idx);
            }
        }

        let mut combined_mle_values = vec![DynamicPolynomialF::ZERO; num_constraints];

        if !linear_on_tag.is_empty() {
            let linear_values = combined_poly_builder::evaluate_combined_polynomials::<_, U>(
                trace_matrix,
                projected_scalars,
                num_constraints,
                &evaluation_point,
                field_cfg,
            )?;

            for idx in linear_on_tag {
                combined_mle_values[idx] = linear_values[idx].clone();
            }
        }

        if !nonlinear_on_tag.is_empty() {
            let row_major = column_major_to_row_major(trace_matrix);
            let values = combined_poly_builder::evaluate_for_constraints::<_, U>(
                &row_major,
                projected_scalars,
                num_constraints,
                field_cfg,
                &nonlinear_on_tag,
                &evaluation_point,
            )?;
            for (&idx, value) in nonlinear_on_tag.iter().zip(values) {
                combined_mle_values[idx] = value;
            }
        }

        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];
        combined_mle_values.iter().for_each(|combined_mle_value| {
            transcript
                .absorb_random_field_slice(&combined_mle_value.coeffs, &mut transcription_buf);
        });

        Ok((
            Proof {
                combined_mle_values,
            },
            ProverState { evaluation_point },
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn prove_combined_typed<F>(
        transcript: &mut impl Transcript,
        trace_matrix: &RowMajorTrace<F>,
        projected_scalars: &HashMap<U::Scalar, DynamicPolynomialF<F>>,
        num_constraints: usize,
        num_vars: usize,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<(Proof<F>, ProverState<F>), IdealCheckError<F, U::Ideal>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
    {
        let ideal_collector = collect_ideals::<U>(num_constraints);
        let on_tag_non_zero_indices: Vec<usize> = ideal_collector
            .ideals
            .iter()
            .zip(ideal_collector.tags.iter())
            .enumerate()
            .filter(|(_, (ideal, tag))| !ideal.is_zero_ideal() && **tag == tag_filter)
            .map(|(idx, _)| idx)
            .collect();

        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        let mut combined_mle_values = vec![DynamicPolynomialF::ZERO; num_constraints];
        if !on_tag_non_zero_indices.is_empty() {
            let computed = combined_poly_builder::evaluate_for_constraints::<_, U>(
                trace_matrix,
                projected_scalars,
                num_constraints,
                field_cfg,
                &on_tag_non_zero_indices,
                &evaluation_point,
            )?;

            for (&ci, val) in on_tag_non_zero_indices.iter().zip(computed) {
                combined_mle_values[ci] = val;
            }
        }

        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];
        combined_mle_values.iter().for_each(|combined_mle_value| {
            transcript
                .absorb_random_field_slice(&combined_mle_value.coeffs, &mut transcription_buf);
        });

        Ok((
            Proof {
                combined_mle_values,
            },
            ProverState { evaluation_point },
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn verify_as_subprotocol_typed<F, IdealOverF, IdealOverFFromRef>(
        transcript: &mut impl Transcript,
        proof: Proof<F>,
        num_constraints: usize,
        num_vars: usize,
        ideal_over_f_from_ref: IdealOverFFromRef,
        field_cfg: &F::Config,
        tag_filter: ConstraintRing,
    ) -> Result<VerifierSubclaim<F>, IdealCheckError<F, IdealOverF>>
    where
        F: InnerTransparentField,
        F::Inner: ConstTranscribable,
        F::Modulus: ConstTranscribable,
        IdealOverF: Ideal + IdealCheck<DynamicPolynomialF<F>>,
        IdealOverFFromRef: Fn(&IdealOrZero<U::Ideal>) -> IdealOverF,
    {
        let mut transcription_buf: Vec<u8> = vec![0; F::Inner::NUM_BYTES];

        let combined_mle_values = proof.combined_mle_values;
        let evaluation_point = transcript.get_field_challenges(num_vars, field_cfg);

        for mle_value in &combined_mle_values {
            transcript.absorb_random_field_slice(&mle_value.coeffs, &mut transcription_buf);
        }

        let ideal_collector = collect_ideals::<U>(num_constraints);

        let (on_tag_ideals, on_tag_values): (Vec<_>, Vec<_>) = ideal_collector
            .ideals
            .iter()
            .zip(ideal_collector.tags.iter())
            .zip(combined_mle_values.iter())
            .filter(|((ideal, tag), _)| !ideal.is_zero_ideal() && **tag == tag_filter)
            .map(|((ideal, _), value)| (ideal_over_f_from_ref(ideal), value.clone()))
            .unzip();

        batched_ideal_check(&on_tag_ideals, &on_tag_values)?;

        Ok(VerifierSubclaim {
            evaluation_point,
            values: combined_mle_values,
        })
    }
}

#[derive(Clone, Debug, Error)]
pub enum IdealCheckError<F: PrimeField, I> {
    #[error("ideal check prover failed to evaluate an mle: {0}")]
    MleEvaluationError(#[from] EvaluationError),
    #[error("mle evaluation ideal check failure: {0}")]
    IdealCollectorError(#[from] BatchedIdealCheckError<DynamicPolynomialF<F>, I>),
    #[error("`eq` polynomial construction failure: {0}")]
    EqPolyConstructionError(#[from] PolyArithErrors),
}

#[cfg(test)]
mod tests {
    use crypto_primitives::{ConstSemiring, crypto_bigint_int::Int, crypto_bigint_monty::MontyField};

    use rand::rng;
    use std::marker::PhantomData;
    use zinc_poly::{
        mle::DenseMultilinearExtension,
        univariate::{dense::DensePolynomial, dynamic::over_field::DynamicPolynomialF},
    };
    use zinc_test_uair::{
        GenerateRandomTrace, TestUairNoMultiplication, TestUairSimpleMultiplication,
    };
    use zinc_transcript::Blake3Transcript;
    use zinc_uair::{
        ConstraintRing, PublicColumnLayout, TotalColumnLayout, TraceRow, Uair, UairTrace,
        constraint_counter::count_constraints,
        ideal::{DegreeOneIdeal, Ideal, IdealCheck},
    };

    use crate::test_utils::{
        LIMBS, run_ideal_check_prover_combined, run_ideal_check_prover_combined_typed,
        run_ideal_check_prover_linear, run_ideal_check_prover_linear_typed, test_config,
    };

    use super::*;

    // TODO(Ilia): These tests are absolute joke.
    //             Once we have time we need to create a comprehensive test suite
    //             akin to the one we have for the PCS or the sumcheck.

    fn do_test<U, IdealOverF, IdealOverFFromRef, const DEGREE_PLUS_ONE: usize>(
        num_vars: usize,
        ideal_over_f_from_ref: IdealOverFFromRef,
    ) where
        U: Uair<Scalar = DensePolynomial<Int<5>, DEGREE_PLUS_ONE>>
            + GenerateRandomTrace<DEGREE_PLUS_ONE, PolyCoeff = Int<5>, Int = Int<5>>
            + IdealCheckProtocol,
        IdealOverF: Ideal + IdealCheck<DynamicPolynomialF<MontyField<LIMBS>>>,
        IdealOverFFromRef: Fn(&IdealOrZero<U::Ideal>) -> IdealOverF + Copy,
    {
        let mut rng = rng();

        // Combined approach
        {
            let transcript = Blake3Transcript::new();
            let (proof, prover_state, ..) = run_ideal_check_prover_combined::<U, DEGREE_PLUS_ONE>(
                num_vars,
                &U::generate_random_trace(num_vars, &mut rng),
                &mut transcript.clone(),
            );

            let num_constraints = count_constraints::<U>();

            let verifier_result = U::verify_as_subprotocol(
                &mut transcript.clone(),
                proof,
                num_constraints,
                num_vars,
                ideal_over_f_from_ref,
                &test_config(),
            )
            .expect("Verification failed");

            assert_eq!(
                prover_state.evaluation_point,
                verifier_result.evaluation_point
            );
        }

        // MLE-first
        {
            let transcript = Blake3Transcript::new();
            let (proof, prover_state, ..) = run_ideal_check_prover_linear::<U, DEGREE_PLUS_ONE>(
                num_vars,
                &U::generate_random_trace(num_vars, &mut rng),
                &mut transcript.clone(),
            );

            let num_constraints = count_constraints::<U>();

            let verifier_result = U::verify_as_subprotocol(
                &mut transcript.clone(),
                proof,
                num_constraints,
                num_vars,
                ideal_over_f_from_ref,
                &test_config(),
            )
            .expect("Verification failed");

            assert_eq!(
                prover_state.evaluation_point,
                verifier_result.evaluation_point
            );
        }
    }

    #[test]
    fn test_successful_verification() {
        let field_cfg = test_config();

        let num_vars = 2;

        // Linear UAIR with non-zero ideals
        do_test::<TestUairNoMultiplication<Int<5>>, _, _, 32>(num_vars, |ideal_over_ring| {
            ideal_over_ring.map(|i| DegreeOneIdeal::from_with_cfg(i, &field_cfg))
        });

        // Non-linear UAIR with all-zero ideals
        do_test::<TestUairSimpleMultiplication<Int<5>>, _, _, 32>(num_vars, |_ideal_over_ring| {
            IdealOrZero::<DegreeOneIdeal<_>>::zero()
        });
    }

    #[derive(Clone, Debug)]
    struct TypedLinearUair<R>(PhantomData<R>);

    impl<R> Uair for TypedLinearUair<R>
    where
        R: ConstSemiring + From<i32> + 'static,
    {
        type Ideal = DegreeOneIdeal<R>;
        type Scalar = DensePolynomial<R, 32>;

        fn signature() -> zinc_uair::UairSignature {
            zinc_uair::UairSignature::new(
                TotalColumnLayout::new(0, 2, 0),
                PublicColumnLayout::default(),
                vec![],
                vec![],
            )
        }

        fn constrain_general<B, FromR, MulByScalar, IFromR>(
            b: &mut B,
            up: TraceRow<B::Expr>,
            _down: TraceRow<B::Expr>,
            _from_ref: FromR,
            _mbs: MulByScalar,
            ideal_from_ref: IFromR,
        ) where
            B: zinc_uair::ConstraintBuilder,
            FromR: Fn(&Self::Scalar) -> B::Expr,
            MulByScalar: Fn(&B::Expr, &Self::Scalar) -> Option<B::Expr>,
            IFromR: Fn(&Self::Ideal) -> B::Ideal,
        {
            let up = up.arbitrary_poly;
            let fp_ideal = ideal_from_ref(&DegreeOneIdeal::new(R::from(2)));
            let z_ideal = ideal_from_ref(&DegreeOneIdeal::new(R::from(3)));

            b.assert_in_ideal_typed(up[0].clone() - &up[1], &fp_ideal, ConstraintRing::Fp);
            b.assert_in_ideal_typed(up[0].clone() + &up[1], &z_ideal, ConstraintRing::Z);
            b.assert_zero(up[0].clone() - &up[0]);
        }
    }

    impl<R> GenerateRandomTrace<32> for TypedLinearUair<R>
    where
        R: ConstSemiring + From<i32> + 'static,
    {
        type PolyCoeff = R;
        type Int = R;

        fn generate_random_trace<Rng: rand::RngCore + ?Sized>(
            num_vars: usize,
            _rng: &mut Rng,
        ) -> UairTrace<'static, R, R, 32, 32> {
            let len = 1 << num_vars;

            // a(X) = X
            let a_poly = DensePolynomial::new([R::from(0), R::from(1)]);
            // b(X) = 12 - 5X
            // Then:
            //   a - b = 6X - 12 = 6 * (X - 2)
            //   a + b = 12 - 4X = -4 * (X - 3)
            // so both typed constraints are satisfied and non-zero.
            let b_poly = DensePolynomial::new([R::from(12), R::from(-5)]);

            let a: DenseMultilinearExtension<DensePolynomial<R, 32>> =
                (0..len).map(|_| a_poly.clone()).collect();

            let b: DenseMultilinearExtension<_> = (0..len).map(|_| b_poly.clone()).collect();

            UairTrace {
                arbitrary_poly: vec![a, b].into(),
                ..Default::default()
            }
        }
    }

    #[test]
    fn typed_linear_prover_zeroes_off_tag_slots() {
        let mut rng = rng();
        let num_vars = 2;
        let field_cfg = test_config();
        let trace = TypedLinearUair::<Int<5>>::generate_random_trace(num_vars, &mut rng);

        let (full_proof, ..) = run_ideal_check_prover_linear::<TypedLinearUair<Int<5>>, 32>(
            num_vars,
            &trace,
            &mut Blake3Transcript::new(),
        );
        let (fp_proof, fp_state, ..) =
            run_ideal_check_prover_linear_typed::<TypedLinearUair<Int<5>>, 32>(
                num_vars,
                &trace,
                &mut Blake3Transcript::new(),
                ConstraintRing::Fp,
            );
        let (z_proof, z_state, ..) =
            run_ideal_check_prover_linear_typed::<TypedLinearUair<Int<5>>, 32>(
                num_vars,
                &trace,
                &mut Blake3Transcript::new(),
                ConstraintRing::Z,
            );

        assert_eq!(fp_proof.combined_mle_values[0], full_proof.combined_mle_values[0]);
        assert_eq!(fp_proof.combined_mle_values[1], DynamicPolynomialF::ZERO);
        assert_eq!(fp_proof.combined_mle_values[2], DynamicPolynomialF::ZERO);

        assert_eq!(z_proof.combined_mle_values[0], DynamicPolynomialF::ZERO);
        assert_eq!(z_proof.combined_mle_values[1], full_proof.combined_mle_values[1]);
        assert_eq!(z_proof.combined_mle_values[2], DynamicPolynomialF::ZERO);

        let fp_verify = TypedLinearUair::<Int<5>>::verify_as_subprotocol_typed(
            &mut Blake3Transcript::new(),
            fp_proof.clone(),
            count_constraints::<TypedLinearUair<Int<5>>>(),
            num_vars,
            |ideal_over_ring| ideal_over_ring.map(|i| DegreeOneIdeal::from_with_cfg(i, &field_cfg)),
            &field_cfg,
            ConstraintRing::Fp,
        )
        .expect("typed fp verification failed");
        let z_verify = TypedLinearUair::<Int<5>>::verify_as_subprotocol_typed(
            &mut Blake3Transcript::new(),
            z_proof.clone(),
            count_constraints::<TypedLinearUair<Int<5>>>(),
            num_vars,
            |ideal_over_ring| ideal_over_ring.map(|i| DegreeOneIdeal::from_with_cfg(i, &field_cfg)),
            &field_cfg,
            ConstraintRing::Z,
        )
        .expect("typed z verification failed");

        assert_eq!(fp_state.evaluation_point, fp_verify.evaluation_point);
        assert_eq!(z_state.evaluation_point, z_verify.evaluation_point);
    }

    #[test]
    fn typed_combined_prover_zeroes_off_tag_slots() {
        let mut rng = rng();
        let num_vars = 2;
        let field_cfg = test_config();
        let trace = TypedLinearUair::<Int<5>>::generate_random_trace(num_vars, &mut rng);

        let (full_proof, ..) = run_ideal_check_prover_combined::<TypedLinearUair<Int<5>>, 32>(
            num_vars,
            &trace,
            &mut Blake3Transcript::new(),
        );
        let (fp_proof, fp_state, ..) =
            run_ideal_check_prover_combined_typed::<TypedLinearUair<Int<5>>, 32>(
                num_vars,
                &trace,
                &mut Blake3Transcript::new(),
                ConstraintRing::Fp,
            );
        let (z_proof, z_state, ..) =
            run_ideal_check_prover_combined_typed::<TypedLinearUair<Int<5>>, 32>(
                num_vars,
                &trace,
                &mut Blake3Transcript::new(),
                ConstraintRing::Z,
            );

        assert_eq!(fp_proof.combined_mle_values[0], full_proof.combined_mle_values[0]);
        assert_eq!(fp_proof.combined_mle_values[1], DynamicPolynomialF::ZERO);
        assert_eq!(fp_proof.combined_mle_values[2], DynamicPolynomialF::ZERO);

        assert_eq!(z_proof.combined_mle_values[0], DynamicPolynomialF::ZERO);
        assert_eq!(z_proof.combined_mle_values[1], full_proof.combined_mle_values[1]);
        assert_eq!(z_proof.combined_mle_values[2], DynamicPolynomialF::ZERO);

        let fp_verify = TypedLinearUair::<Int<5>>::verify_as_subprotocol_typed(
            &mut Blake3Transcript::new(),
            fp_proof.clone(),
            count_constraints::<TypedLinearUair<Int<5>>>(),
            num_vars,
            |ideal_over_ring| ideal_over_ring.map(|i| DegreeOneIdeal::from_with_cfg(i, &field_cfg)),
            &field_cfg,
            ConstraintRing::Fp,
        )
        .expect("typed fp verification failed");
        let z_verify = TypedLinearUair::<Int<5>>::verify_as_subprotocol_typed(
            &mut Blake3Transcript::new(),
            z_proof.clone(),
            count_constraints::<TypedLinearUair<Int<5>>>(),
            num_vars,
            |ideal_over_ring| ideal_over_ring.map(|i| DegreeOneIdeal::from_with_cfg(i, &field_cfg)),
            &field_cfg,
            ConstraintRing::Z,
        )
        .expect("typed z verification failed");

        assert_eq!(fp_state.evaluation_point, fp_verify.evaluation_point);
        assert_eq!(z_state.evaluation_point, z_verify.evaluation_point);
    }
}
