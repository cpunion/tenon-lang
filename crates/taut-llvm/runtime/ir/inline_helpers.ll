
define internal void @__tn_rc_set_rc_mask(i64 %p, i64 %mask) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %do, label %done
do:
  %obj = inttoptr i64 %p to ptr
  %mp = getelementptr inbounds i8, ptr %obj, i64 32
  store i64 %mask, ptr %mp, align 8, !tbaa !9
  br label %done
done:
  ret void
}

define internal i64 @__tn_cstruct_data_ptr(i64 %p) alwaysinline nounwind willreturn memory(none) {
entry:
  %is0 = icmp eq i64 %p, 0
  %d = add i64 %p, 40
  %res = select i1 %is0, i64 0, i64 %d
  ret i64 %res
}

define internal i64 @__tn_slot_get(i64 %p, i64 %idx) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %v = load i64, ptr %fp, align 8, !tbaa !10
  ret i64 %v
}

define internal void @__tn_slot_set_prim(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  store i64 %val, ptr %fp, align 8, !tbaa !10
  ret void
}

define internal void @__tn_slot_set_rc(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %old = load i64, ptr %fp, align 8, !tbaa !10
  store i64 %val, ptr %fp, align 8, !tbaa !10
  call void @__tn_rc_dec(i64 %old)
  ret void
}

define internal i64 @__tn_list_get(i64 %p, i64 %idx) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %oob
chk:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %oob
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %v = load i64, ptr %fp, align 8, !tbaa !10
  ret i64 %v
oob:
  ret i64 0
}

define internal i64 @__tn_list_get_nonnull(i64 %p, i64 %idx) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %oob
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %v = load i64, ptr %fp, align 8, !tbaa !10
  ret i64 %v
oob:
  ret i64 0
}

define internal i64 @__tn_list_get_unchecked(i64 %p, i64 %idx) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %v = load i64, ptr %fp, align 8, !tbaa !10
  ret i64 %v
}

define internal void @__tn_list_set_prim_unchecked(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  store i64 %val, ptr %fp, align 8, !tbaa !10
  ret void
}

define internal void @__tn_list_set_prim(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %done
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  store i64 %val, ptr %fp, align 8, !tbaa !10
  br label %done
done:
  ret void
}

define internal void @__tn_list_set_prim_nonnull(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %done
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  store i64 %val, ptr %fp, align 8, !tbaa !10
  br label %done
done:
  ret void
}

define internal void @__tn_list_set_rc(i64 %p, i64 %idx, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %chk, label %done
chk:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %done
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %fp = getelementptr inbounds i64, ptr %base, i64 %idx
  %old = load i64, ptr %fp, align 8, !tbaa !10
  store i64 %val, ptr %fp, align 8, !tbaa !10
  call void @__tn_rc_dec(i64 %old)
  br label %done
done:
  ret void
}

define internal i64 @__tn_rc_len(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %do, label %ret0
do:
  %obj = inttoptr i64 %p to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  ret i64 %len
ret0:
  ret i64 0
}

define internal i64 @__tn_rc_tag(i64 %p) alwaysinline {
entry:
  %nz = icmp ne i64 %p, 0
  br i1 %nz, label %do, label %retm1
do:
  %obj = inttoptr i64 %p to ptr
  %tp = getelementptr inbounds i8, ptr %obj, i64 8
  %tag = load i64, ptr %tp, align 8, !tbaa !7
  ret i64 %tag
retm1:
  ret i64 -1
}

define internal i64 @__tn_byte_at(i64 %s, i64 %idx) alwaysinline {
entry:
  %nz = icmp ne i64 %s, 0
  br i1 %nz, label %chk, label %oob
chk:
  %obj = inttoptr i64 %s to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %oob
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %bp = getelementptr inbounds i8, ptr %base, i64 %idx
  %b = load i8, ptr %bp, align 1, !tbaa !10
  %ext = zext i8 %b to i64
  ret i64 %ext
oob:
  ret i64 -1
}

define internal i64 @__tn_buf_push_byte(i64 %h, i64 %byte_val) alwaysinline {
entry:
  %nz = icmp ne i64 %h, 0
  br i1 %nz, label %chk, label %ret0
chk:
  %bp = inttoptr i64 %h to ptr
  %lp = getelementptr inbounds i8, ptr %bp, i64 8
  %cp = getelementptr inbounds i8, ptr %bp, i64 16
  %len = load i64, ptr %lp, align 8
  %cap = load i64, ptr %cp, align 8
  %ok = icmp ult i64 %len, %cap
  br i1 %ok, label %fast, label %slow
fast:
  %dp = load ptr, ptr %bp, align 8
  %dst = getelementptr inbounds i8, ptr %dp, i64 %len
  %b8 = trunc i64 %byte_val to i8
  store i8 %b8, ptr %dst, align 1
  %nlen = add nuw i64 %len, 1
  store i64 %nlen, ptr %lp, align 8
  ret i64 %nlen
slow:
  %r = tail call i64 @taut_buf_push_byte(i64 %h, i64 %byte_val)
  ret i64 %r
ret0:
  ret i64 0
}

define internal i64 @__tn_text_eq(i64 %a, i64 %b) alwaysinline {
entry:
  %same = icmp eq i64 %a, %b
  br i1 %same, label %ret1, label %chk_nz
chk_nz:
  %anz = icmp ne i64 %a, 0
  %bnz = icmp ne i64 %b, 0
  %both = and i1 %anz, %bnz
  br i1 %both, label %chk_len, label %ret0
chk_len:
  %pa = inttoptr i64 %a to ptr
  %pb = inttoptr i64 %b to ptr
  %la_p = getelementptr inbounds i8, ptr %pa, i64 16
  %lb_p = getelementptr inbounds i8, ptr %pb, i64 16
  %la = load i64, ptr %la_p, align 8, !tbaa !8
  %lb = load i64, ptr %lb_p, align 8, !tbaa !8
  %leq = icmp eq i64 %la, %lb
  br i1 %leq, label %cmp_mem, label %ret0
cmp_mem:
  %ba = getelementptr inbounds i8, ptr %pa, i64 40
  %bb = getelementptr inbounds i8, ptr %pb, i64 40
  %mc = call i32 @memcmp(ptr %ba, ptr %bb, i64 %la)
  %eq = icmp eq i32 %mc, 0
  %res = zext i1 %eq to i64
  ret i64 %res
ret1:
  ret i64 1
ret0:
  ret i64 0
}

define internal i64 @__tn_bytes_len(i64 %b) alwaysinline {
entry:
  %nz = icmp ne i64 %b, 0
  br i1 %nz, label %ok, label %z
ok:
  %obj = inttoptr i64 %b to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  ret i64 %len
z:
  ret i64 0
}

define internal i64 @__tn_bytes_get(i64 %b, i64 %idx) alwaysinline {
entry:
  %nz = icmp ne i64 %b, 0
  br i1 %nz, label %chk, label %oob
chk:
  %obj = inttoptr i64 %b to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %inb, label %oob
inb:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %bp = getelementptr inbounds i8, ptr %base, i64 %idx
  %v = load i8, ptr %bp, align 1, !tbaa !10
  %ext = zext i8 %v to i64
  ret i64 %ext
oob:
  ret i64 0
}

define internal i64 @__tn_bytes_set(i64 %b, i64 %idx, i64 %val) alwaysinline {
entry:
  %nz = icmp ne i64 %b, 0
  %ge0 = icmp sge i64 %idx, 0
  %pre = and i1 %nz, %ge0
  br i1 %pre, label %do, label %retb
do:
  %u = call i64 @__tn_rc_ensure_unique(i64 %b)
  %obj = inttoptr i64 %u to ptr
  %lp = getelementptr inbounds i8, ptr %obj, i64 16
  %len = load i64, ptr %lp, align 8, !tbaa !8
  %ok = icmp ult i64 %idx, %len
  br i1 %ok, label %st, label %retu
st:
  %base = getelementptr inbounds i8, ptr %obj, i64 40
  %bp = getelementptr inbounds i8, ptr %base, i64 %idx
  %v8 = trunc i64 %val to i8
  store i8 %v8, ptr %bp, align 1, !tbaa !10
  ret i64 %u
retu:
  ret i64 %u
retb:
  ret i64 %b
}

define internal i64 @__tn_buf_push_str(i64 %h, i64 %s) alwaysinline {
entry:
  %hnz = icmp ne i64 %h, 0
  %snz = icmp ne i64 %s, 0
  %both = and i1 %hnz, %snz
  br i1 %both, label %chk, label %ret0
chk:
  %sobj = inttoptr i64 %s to ptr
  %slp = getelementptr inbounds i8, ptr %sobj, i64 16
  %n = load i64, ptr %slp, align 8, !tbaa !8
  %bp = inttoptr i64 %h to ptr
  %lp = getelementptr inbounds i8, ptr %bp, i64 8
  %len = load i64, ptr %lp, align 8
  %hasn = icmp sgt i64 %n, 0
  br i1 %hasn, label %chk_cap, label %retlen
chk_cap:
  %cp = getelementptr inbounds i8, ptr %bp, i64 16
  %cap = load i64, ptr %cp, align 8
  %nlen = add nuw i64 %len, %n
  %ok = icmp ule i64 %nlen, %cap
  br i1 %ok, label %fast, label %slow
fast:
  %dp = load ptr, ptr %bp, align 8
  %dst = getelementptr inbounds i8, ptr %dp, i64 %len
  %src = getelementptr inbounds i8, ptr %sobj, i64 40
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false)
  store i64 %nlen, ptr %lp, align 8
  ret i64 %nlen
slow:
  %r = tail call i64 @taut_buf_push_str(i64 %h, i64 %s)
  ret i64 %r
retlen:
  ret i64 %len
ret0:
  ret i64 0
}

define internal i64 @__tn_buf_push_slice(i64 %h, i64 %s, i64 %start, i64 %end) alwaysinline {
entry:
  %hnz = icmp ne i64 %h, 0
  %snz = icmp ne i64 %s, 0
  %ge0 = icmp sge i64 %start, 0
  %lt = icmp slt i64 %start, %end
  %a0 = and i1 %hnz, %snz
  %a1 = and i1 %ge0, %lt
  %pre = and i1 %a0, %a1
  br i1 %pre, label %chk, label %slow
chk:
  %sobj = inttoptr i64 %s to ptr
  %slp = getelementptr inbounds i8, ptr %sobj, i64 16
  %slen = load i64, ptr %slp, align 8, !tbaa !8
  %eok = icmp ule i64 %end, %slen
  br i1 %eok, label %chk_cap, label %slow
chk_cap:
  %n = sub nuw i64 %end, %start
  %bp = inttoptr i64 %h to ptr
  %lp = getelementptr inbounds i8, ptr %bp, i64 8
  %cp = getelementptr inbounds i8, ptr %bp, i64 16
  %len = load i64, ptr %lp, align 8
  %cap = load i64, ptr %cp, align 8
  %nlen = add nuw i64 %len, %n
  %ok = icmp ule i64 %nlen, %cap
  br i1 %ok, label %fast, label %slow
fast:
  %dp = load ptr, ptr %bp, align 8
  %dst = getelementptr inbounds i8, ptr %dp, i64 %len
  %base = getelementptr inbounds i8, ptr %sobj, i64 40
  %src = getelementptr inbounds i8, ptr %base, i64 %start
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %n, i1 false)
  store i64 %nlen, ptr %lp, align 8
  ret i64 %nlen
slow:
  %r = tail call i64 @taut_buf_push_slice(i64 %h, i64 %s, i64 %start, i64 %end)
  ret i64 %r
}
