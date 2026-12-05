
define internal i64 @__tn_rc_inc(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %pos = icmp sgt i64 %rc, 0
  br i1 %pos, label %inc, label %done
inc:
  %nrc = add nsw i64 %rc, 1
  store i64 %nrc, ptr %obj, align 8, !tbaa !6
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
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %pos = icmp sgt i64 %rc, 0
  br i1 %pos, label %dec, label %done
dec:
  %nrc = add nsw i64 %rc, -1
  store i64 %nrc, ptr %obj, align 8, !tbaa !6
  %zero = icmp sle i64 %nrc, 0
  br i1 %zero, label %free, label %done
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
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %uniq = icmp eq i64 %rc, 1
  br i1 %uniq, label %retp, label %slow
slow:
  %cow = call i64 @taut_rc_ensure_unique(i64 %p)
  call void @__tn_assume_unique(i64 %cow)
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
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %u1 = icmp eq i64 %rc, 1
  call void @llvm.assume(i1 %u1)
  ret void
}

define internal i64 @__tn_list_push(i64 %p, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %u1 = icmp eq i64 %rc, 1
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
  %res = call i64 @taut_list_push(i64 %p, i64 %val)
  call void @__tn_assume_unique(i64 %res)
  ret i64 %res
}

define internal i64 @__tn_flat_list_push(i64 %p, i64 %expect_tag, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %u1 = icmp eq i64 %rc, 1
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
  %res = call i64 @taut_flat_list_push(i64 %p, i64 %eb, ptr %vp)
  call void @__tn_assume_unique(i64 %res)
  ret i64 %res
}

define internal i64 @__tn_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %slow
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %u1 = icmp eq i64 %rc, 1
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
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %dst = getelementptr inbounds i8, ptr %base, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %vp, i64 %eb, i1 false)
  %nlen = add nsw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8, !tbaa !8
  ret i64 %p
slow:
  %res = call i64 @taut_flat_pod_list_push(i64 %p, i64 %eb, ptr %vp)
  call void @__tn_assume_unique(i64 %res)
  ret i64 %res
}

define internal i64 @__tn_list_pop_shrink(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk_rc, label %ret0
chk_rc:
  %obj = inttoptr i64 %p to ptr
  %rc = load i64, ptr %obj, align 8, !tbaa !6
  %u1 = icmp eq i64 %rc, 1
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
  %res = call i64 @taut_list_pop_shrink(i64 %p)
  call void @__tn_assume_unique(i64 %res)
  ret i64 %res
retp:
  ret i64 %p
ret0:
  ret i64 0
}
