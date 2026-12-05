//! Canonical backend-agnostic type layouts, tags, and `>64`-field overflow RC bitmaps.
//!
//! Computed once from a [`PreparedProgram`] and consumed identically by Cranelift JIT
//! (`taut-codegen`), LLVM AOT (`taut-llvm`), and WASM32 (`taut-llvm::wasm_llvm`),
//! guaranteeing bit-identical tag assignments, field offsets, C struct layouts, POD eligibility,
//! and overflow RC bitmap words across every backend.

use std::collections::{BTreeMap, BTreeSet};
use taut_syntax::{
    Expr, ExternFnDecl, Item, LayoutEngine, StructByteLayout, TypeExpr, is_c_layout_attrs,
};

use crate::common::is_rc_type_expr;
use crate::lower_interfaces::PreparedProgram;

/// Canonical runtime header tags (matching `taut_rt::perceus` & `taut_perceus_core.c`).
pub const TAG_ERR: i64 = 0;
pub const TAG_OK: i64 = 1;
pub const TAG_NONE: i64 = 2;
pub const TAG_SOME: i64 = 3;
pub const TAG_TUPLE: i64 = 9;
pub const TAG_CSTRUCT: i64 = 12;
pub const TAG_ENUM_BASE: i64 = 100;
pub const TAG_RECORD_BASE: i64 = 10_000;
/// Sentinel `rc_mask` meaning `fields[len]` stores a static `*const u64` bitmap pointer.
pub const RC_MASK_OVERFLOW: u64 = u64::MAX - 1;

/// Encoded Perceus RC bitmap for a record or stackless async frame.
///
/// - When all RC-managed slots sit in `0..64`, `inline_mask` holds the 64-bit bitmask directly
///   and `overflow_words` is empty (zero extra heap slot / zero pointer indirection).
/// - When any RC-managed slot sits at index `>= 64`, `inline_mask` is [`RC_MASK_OVERFLOW`]
///   and `overflow_words` holds `ceil(total_slots / 64)` 64-bit bitmap words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RcBitmap {
    pub inline_mask: i64,
    pub overflow_words: Vec<u64>,
}

impl RcBitmap {
    pub fn from_rc_indices(total_slots: usize, rc_indices: &[usize]) -> Self {
        let has_overflow = rc_indices.iter().any(|&idx| idx >= 64);
        if has_overflow {
            let num_words = total_slots.div_ceil(64).max(1);
            let mut words = vec![0u64; num_words];
            for &idx in rc_indices {
                let word = idx >> 6;
                if word < words.len() {
                    words[word] |= 1u64 << (idx & 63);
                }
            }
            Self {
                inline_mask: RC_MASK_OVERFLOW as i64,
                overflow_words: words,
            }
        } else {
            let mut mask = 0u64;
            for &idx in rc_indices {
                mask |= 1u64 << idx;
            }
            Self {
                inline_mask: mask as i64,
                overflow_words: Vec::new(),
            }
        }
    }

    #[inline]
    pub fn is_overflow(&self) -> bool {
        !self.overflow_words.is_empty()
    }

    #[inline]
    pub fn slot_is_rc(&self, idx: usize) -> bool {
        if self.is_overflow() {
            let word = idx >> 6;
            word < self.overflow_words.len()
                && ((self.overflow_words[word] >> (idx & 63)) & 1) != 0
        } else {
            idx < 64 && (((self.inline_mask as u64) >> idx) & 1) != 0
        }
    }
}

#[derive(Debug, Clone)]
pub struct FieldLayout {
    pub name: String,
    pub ty: TypeExpr,
    pub preds: Vec<Expr>,
    pub is_rc: bool,
}

#[derive(Debug, Clone)]
pub struct RecordLayout {
    pub tag: i64,
    pub fields: Vec<FieldLayout>,
    pub rc_mask: i64,
    pub rc_mask_words: Vec<u64>,
    pub where_clauses: Vec<Expr>,
    pub c_layout: Option<StructByteLayout>,
    pub has_drop: bool,
}

impl RecordLayout {
    /// True when the record is a flat scalar-only POD value (no RC fields, no `Drop`, no C-struct layout).
    #[inline]
    pub fn is_pod(&self) -> bool {
        self.c_layout.is_none()
            && !self.has_drop
            && self.rc_mask == 0
            && self.rc_mask_words.is_empty()
            && self.fields.iter().all(|f| !f.is_rc)
    }

    /// True when the record is a small POD value (`1..=8` scalar fields) eligible for flat unboxed
    /// `List[Rec]` storage and `sret`/stack-alloca scalar promotion.
    #[inline]
    pub fn is_small_pod(&self) -> bool {
        self.is_pod() && !self.fields.is_empty() && self.fields.len() <= 8
    }
}

#[derive(Debug, Clone)]
pub struct EnumVariantLayout {
    pub enum_name: String,
    pub payload_tys: Vec<TypeExpr>,
}

#[derive(Debug, Clone)]
pub struct FnMeta {
    pub params_inout: Vec<bool>,
    pub param_tys: Vec<TypeExpr>,
    pub ret_ty: Option<TypeExpr>,
    pub returns_rc: bool,
}

/// Unified ABI layout table computed once per [`PreparedProgram`] for all codegen backends.
#[derive(Debug, Clone)]
pub struct LayoutTable {
    pub layout_engine: LayoutEngine,
    pub alias_preds: BTreeMap<String, Expr>,
    pub alias_bases: BTreeMap<String, TypeExpr>,
    pub record_names: BTreeSet<String>,
    pub enum_names: BTreeSet<String>,
    pub records: BTreeMap<String, RecordLayout>,
    pub field_to_idx: BTreeMap<String, usize>,
    pub enum_tags: BTreeMap<String, i64>,
    pub enum_variants: BTreeMap<String, EnumVariantLayout>,
    pub extern_fns: BTreeMap<String, ExternFnDecl>,
}

impl LayoutTable {
    pub fn compute(prepared: &PreparedProgram) -> Self {
        let program = &prepared.program;
        let layout_engine = LayoutEngine::from_program(program);

        let mut alias_preds: BTreeMap<String, Expr> = BTreeMap::new();
        let mut alias_bases: BTreeMap<String, TypeExpr> = BTreeMap::new();
        for item in &program.items {
            if let Item::TypeAlias(ta) = item {
                alias_bases.insert(ta.name.clone(), ta.base.clone());
                if let Some(p) = &ta.predicate {
                    alias_preds.insert(ta.name.clone(), p.clone());
                }
            }
        }

        let record_names: BTreeSet<String> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Record(r) if r.type_params.is_empty() => Some(r.name.clone()),
                Item::Union(u) => Some(u.name.clone()),
                _ => None,
            })
            .collect();
        let enum_names: BTreeSet<String> = program
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Enum(e) => Some(e.name.clone()),
                _ => None,
            })
            .collect();

        let mut records: BTreeMap<String, RecordLayout> = BTreeMap::new();
        let mut field_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        let mut enum_tags: BTreeMap<String, i64> = BTreeMap::new();
        let mut enum_variants: BTreeMap<String, EnumVariantLayout> = BTreeMap::new();
        let mut extern_fns: BTreeMap<String, ExternFnDecl> = BTreeMap::new();
        enum_tags.insert("Err".into(), TAG_ERR);
        enum_tags.insert("Ok".into(), TAG_OK);
        enum_tags.insert("None".into(), TAG_NONE);
        enum_tags.insert("Some".into(), TAG_SOME);

        let drop_types: BTreeSet<String> = prepared
            .drop_impls
            .iter()
            .map(|d| d.target_type.clone())
            .collect();
        let mut next_rec_tag = TAG_RECORD_BASE;
        let mut next_enum_tag = TAG_ENUM_BASE;

        for item in &program.items {
            match item {
                Item::Record(r) if r.type_params.is_empty() => {
                    let c_layout = if is_c_layout_attrs(&r.attrs) {
                        layout_engine.struct_layout(&r.name)
                    } else {
                        None
                    };
                    let mut fields = Vec::with_capacity(r.fields.len());
                    let mut rc_indices: Vec<usize> = Vec::new();
                    for (idx, f) in r.fields.iter().enumerate() {
                        let tname = f.ty.display_name();
                        let mut preds = Vec::new();
                        if let Some(ap) = alias_preds.get(&tname) {
                            preds.push(ap.clone());
                        }
                        if let Some(fp) = &f.predicate {
                            preds.push(fp.clone());
                        }
                        let is_rc = c_layout.is_none()
                            && is_rc_type_expr(&f.ty, &alias_bases, &record_names, &enum_names);
                        if is_rc {
                            rc_indices.push(idx);
                        }
                        fields.push(FieldLayout {
                            name: f.name.clone(),
                            ty: f.ty.clone(),
                            preds,
                            is_rc,
                        });
                        field_to_idx.entry(f.name.clone()).or_insert(idx);
                    }
                    let bitmap = RcBitmap::from_rc_indices(r.fields.len(), &rc_indices);
                    records.insert(
                        r.name.clone(),
                        RecordLayout {
                            tag: next_rec_tag,
                            fields,
                            rc_mask: bitmap.inline_mask,
                            rc_mask_words: bitmap.overflow_words,
                            where_clauses: r.where_clauses.clone(),
                            c_layout,
                            has_drop: drop_types.contains(&r.name),
                        },
                    );
                    next_rec_tag += 1;
                }
                Item::Union(u) => {
                    let c_layout = layout_engine.union_layout(&u.name);
                    let mut fields = Vec::with_capacity(u.fields.len());
                    for (idx, f) in u.fields.iter().enumerate() {
                        fields.push(FieldLayout {
                            name: f.name.clone(),
                            ty: f.ty.clone(),
                            preds: Vec::new(),
                            is_rc: false,
                        });
                        field_to_idx.entry(f.name.clone()).or_insert(idx);
                    }
                    records.insert(
                        u.name.clone(),
                        RecordLayout {
                            tag: TAG_CSTRUCT,
                            fields,
                            rc_mask: 0,
                            rc_mask_words: Vec::new(),
                            where_clauses: Vec::new(),
                            c_layout,
                            has_drop: false,
                        },
                    );
                }
                Item::ExternFn(ef) => {
                    extern_fns.insert(ef.name.clone(), ef.clone());
                }
                Item::Enum(e) => {
                    for v in &e.variants {
                        let payload_tys: Vec<TypeExpr> =
                            v.fields.iter().map(|f| f.ty.clone()).collect();
                        let vl = EnumVariantLayout {
                            enum_name: e.name.clone(),
                            payload_tys,
                        };
                        enum_tags.insert(v.name.clone(), next_enum_tag);
                        enum_tags.insert(format!("{}.{}", e.name, v.name), next_enum_tag);
                        enum_variants.insert(v.name.clone(), vl.clone());
                        enum_variants.insert(format!("{}.{}", e.name, v.name), vl);
                        next_enum_tag += 1;
                    }
                }
                _ => {}
            }
        }

        Self {
            layout_engine,
            alias_preds,
            alias_bases,
            record_names,
            enum_names,
            records,
            field_to_idx,
            enum_tags,
            enum_variants,
            extern_fns,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower_interfaces::prepare_program_for_codegen;
    use taut_syntax::parse;

    #[test]
    fn rc_bitmap_encodes_inline_and_overflow_slots_identically() {
        let small = RcBitmap::from_rc_indices(8, &[0, 3, 7]);
        assert!(!small.is_overflow());
        assert_eq!(small.inline_mask as u64, (1 << 0) | (1 << 3) | (1 << 7));
        assert!(small.slot_is_rc(0));
        assert!(!small.slot_is_rc(1));
        assert!(small.slot_is_rc(7));

        let big = RcBitmap::from_rc_indices(70, &[0, 63, 64, 69]);
        assert!(big.is_overflow());
        assert_eq!(big.inline_mask, RC_MASK_OVERFLOW as i64);
        assert_eq!(big.overflow_words.len(), 2);
        assert_eq!(big.overflow_words[0], (1u64 << 0) | (1u64 << 63));
        assert_eq!(big.overflow_words[1], (1u64 << 0) | (1u64 << 5));
        assert!(big.slot_is_rc(0));
        assert!(big.slot_is_rc(63));
        assert!(big.slot_is_rc(64));
        assert!(big.slot_is_rc(69));
        assert!(!big.slot_is_rc(1));
        assert!(!big.slot_is_rc(65));
    }

    #[test]
    fn layout_table_computes_pod_and_70_field_overflow_record_consistently() {
        let mut src = String::from(
            "pub record Vec2 { x Float, y Float }\n\
             pub record Wide {\n",
        );
        for i in 0..70 {
            if matches!(i, 0 | 63 | 64 | 69) {
                src.push_str(&format!("    f{i} Text\n"));
            } else {
                src.push_str(&format!("    f{i} Int\n"));
            }
        }
        src.push_str("}\npub fn main() Int { 0 }\n");

        let prog = parse(&src).unwrap();
        let prep = prepare_program_for_codegen(&prog).unwrap();
        let table = LayoutTable::compute(&prep);

        let v2 = table.records.get("Vec2").unwrap();
        assert!(v2.is_pod());
        assert!(v2.is_small_pod());
        assert_eq!(v2.rc_mask, 0);
        assert!(v2.rc_mask_words.is_empty());

        let wide = table.records.get("Wide").unwrap();
        assert!(!wide.is_pod());
        assert_eq!(wide.fields.len(), 70);
        assert_eq!(wide.rc_mask, RC_MASK_OVERFLOW as i64);
        assert_eq!(wide.rc_mask_words.len(), 2);
        assert_eq!(wide.rc_mask_words[0], (1u64 << 0) | (1u64 << 63));
        assert_eq!(wide.rc_mask_words[1], (1u64 << 0) | (1u64 << 5));
    }
}
