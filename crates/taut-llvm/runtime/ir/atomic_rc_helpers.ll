
@taut_tls_owner_tid = external thread_local global i32

define internal i64 @__tn_rc_inc(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load atomic i64, ptr %obj monotonic, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_inc, label %shared_chk
fast_inc:
  %nxt = add i64 %rc, 1
  store atomic i64 %nxt, ptr %obj monotonic, align 8
  br label %done
shared_chk:
  %src = load atomic i64, ptr %obj monotonic, align 8
  %pos = icmp sgt i64 %src, 0
  br i1 %pos, label %atomic_inc, label %done
atomic_inc:
  %old = atomicrmw add ptr %obj, i64 1 monotonic, align 8
  br label %done
done:
  ret i64 %p
}

define internal void @__tn_rc_dec(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load atomic i64, ptr %obj monotonic, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_dec, label %shared_chk
fast_dec:
  %cnt = trunc i64 %rc to i32
  %is1 = icmp ule i32 %cnt, 1
  br i1 %is1, label %free, label %fast_sub
fast_sub:
  %nxt = sub i64 %rc, 1
  store atomic i64 %nxt, ptr %obj monotonic, align 8
  br label %done
shared_chk:
  %src = load atomic i64, ptr %obj acquire, align 8
  %pos = icmp sgt i64 %src, 0
  br i1 %pos, label %atomic_dec, label %done
atomic_dec:
  %old = atomicrmw sub ptr %obj, i64 1 acq_rel, align 8
  %ocnt = trunc i64 %old to i32
  %was1 = icmp ule i32 %ocnt, 1
  br i1 %was1, label %free, label %done
free:
  tail call void @taut_rc_free_obj(i64 %p)
  br label %done
done:
  ret void
}

define internal i64 @__tn_rc_ensure_unique(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %ret0
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load atomic i64, ptr %obj monotonic, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %mine = icmp eq i32 %own, %me
  br i1 %mine, label %fast_uniq, label %shared_uniq
fast_uniq:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %retp, label %slow
shared_uniq:
  %src = load atomic i64, ptr %obj acquire, align 8
  %scnt = trunc i64 %src to i32
  %su1 = icmp eq i32 %scnt, 1
  br i1 %su1, label %retp, label %slow
slow:
  %cow = tail call i64 @taut_rc_ensure_unique(i64 %p)
  ret i64 %cow
retp:
  ret i64 %p
ret0:
  ret i64 0
}

define internal void @__tn_assume_unique(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  call void @llvm.assume(i1 %nz)
  ret void
}

define internal i64 @__tn_list_push(i64 %p, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %ok = icmp ult i64 %len, %cap
  br i1 %ok, label %fast, label %slow
fast:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %len
  store i64 %val, ptr %fp, align 8, !tbaa !16
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_list_push(i64 %p, i64 %val)
  ret i64 %res
}

define internal i64 @__tn_flat_list_push(i64 %p, i64 %expect_tag, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_tag, label %slow
chk_tag:
  %tp = getelementptr inbounds i8, ptr %obj, i64 8
  %tag = load i64, ptr %tp, align 8, !tbaa !7
  %tok = icmp eq i64 %tag, %expect_tag
  br i1 %tok, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %off = mul i64 %len, %eb
  %end = add i64 %off, %eb
  %cap_b = shl i64 %cap, 3
  %ok = icmp ule i64 %end, %cap_b
  br i1 %ok, label %fast, label %slow
fast:
  %is_simd = icmp uge i64 %eb, 16
  %hdr_off = select i1 %is_simd, i64 64, i64 40
  %base = getelementptr inbounds i8, ptr %obj, i64 %hdr_off
  %dst = getelementptr inbounds i8, ptr %base, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %vp, i64 %eb, i1 false)
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_flat_list_push(i64 %p, i64 %eb, ptr %vp)
  ret i64 %res
}

define internal i64 @__tn_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_tag, label %slow
chk_tag:
  %tp = getelementptr inbounds i8, ptr %obj, i64 8
  %tag = load i64, ptr %tp, align 8, !tbaa !7
  %tok = icmp eq i64 %tag, 21
  br i1 %tok, label %chk_cap, label %slow
chk_cap:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %cp = getelementptr inbounds i8, ptr %obj, i64 24
  %cap = load i64, ptr %cp, align 8, !tbaa !12
  %off = mul i64 %len, %eb
  %end = add i64 %off, %eb
  %cap_b = shl i64 %cap, 3
  %ok = icmp ule i64 %end, %cap_b
  br i1 %ok, label %fast, label %slow
fast:
  %base = getelementptr inbounds i8, ptr %obj, i64 64
  %dst = getelementptr inbounds i8, ptr %base, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %vp, i64 %eb, i1 false)
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp)
  ret i64 %res
}

define internal i64 @__tn_list_pop_shrink(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %ret0
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8
  %hi = lshr i64 %rc, 32
  %own = trunc i64 %hi to i32
  %me = load i32, ptr @taut_tls_owner_tid, align 4
  %own_nz = icmp ne i32 %own, 0
  %own_eq = icmp eq i32 %own, %me
  %mine = and i1 %own_nz, %own_eq
  br i1 %mine, label %chk_cnt, label %slow
chk_cnt:
  %cnt = trunc i64 %rc to i32
  %u1 = icmp eq i32 %cnt, 1
  br i1 %u1, label %chk_mask, label %slow
chk_mask:
  %mp = getelementptr inbounds i8, ptr %obj, i64 32
  %mask = load i64, ptr %mp, align 8, !tbaa !9
  %prim = icmp eq i64 %mask, 0
  br i1 %prim, label %chk_len, label %slow
chk_len:
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %pos = icmp sgt i64 %len, 0
  br i1 %pos, label %fast, label %retp
fast:
  %nlen = add nsw i64 %len, -1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = tail call i64 @taut_list_pop_shrink(i64 %p)
  ret i64 %res
retp:
  ret i64 %p
ret0:
  ret i64 0
}
