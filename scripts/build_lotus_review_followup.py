"""Build the unresolved-only review page after first-round ingestion."""
import json,copy
from pathlib import Path
r=Path('reports/manual_review');h=(r/'lotus_review.html').read_text();d=json.loads(h.split('<script id="payload" type="application/json">')[1].split('</script>')[0]);plan=json.loads((r/'corrections/corrections.json').read_text());cards={c['id']:c for c in d['cards']}
texts={'uncertain_or_unspecified_label':'Chưa đủ căn cứ hoặc chưa chọn nhãn. Ghi rõ giữ lại / chưa rõ; không tự xoá ảnh.', 'possible_missing_seed_needs_manual_bbox':'Bạn xác nhận vùng này là hạt. Cần vẽ bbox đúng trước khi thêm annotation.', 'conflicting_labels_same_existing_box':'Mâu thuẫn cùng một hạt: bbox hiện có được giữ immature nhưng vùng dự đoán trùng được chọn mature. Hãy thống nhất nhãn.'}
chosen=[]
for case in plan['pending']:
 for ident in case['ids']:
  c=copy.deepcopy(cards[ident]);c['original_review_id']=ident;c['id']=ident+':round2';c['review_reason']=texts[case['reason']];chosen.append(c)
d['cards']=chosen;ids={c['image_id'] for c in chosen};d['images']=[x for x in d['images'] if x['id'] in ids];d['schema']='lotus_manual_review_followup_v1';d['review_round']=2
t=Path('scripts/lotus_manual_review.html').read_text().replace("const key='lotus-review-'", "const key='lotus-review-followup-'").replace('lotus_review_decisions.json','lotus_review_followup.json')
t=t.replace('</h3><p class="tag">',"</h3><p>'+esc(c.review_reason||'')+'</p><p class=\"tag\">")
t=t.replace('Duyệt nhãn hạt sen','Duyệt bổ sung — 7 trường hợp')
t=t.replace('<div id="cards"></div>', '<p><b>Vẽ bbox:</b> mở ảnh đầy đủ, bấm góc trên-trái rồi góc dưới-phải quanh hạt. Khung đỏ là bbox đề xuất, không phải annotation đã áp dụng. Bấm lại hai điểm để thay. Bấm “Xuất kết quả JSON” khi xong.</p><div id="cards"></div>')
t=t.replace('});progress()}','});bindBoxes();progress()}')
js='''
function bindBoxes(){document.querySelectorAll('img.context').forEach(img=>{
 const article=img.closest('article'),id=article.dataset.id,card=D.cards.find(c=>c.id===id),im=D.images.find(x=>x.id===card.image_id);
 const wrap=document.createElement('div');wrap.style.cssText='position:relative;display:inline-block;max-width:100%';img.parentNode.insertBefore(wrap,img);wrap.appendChild(img);
 const rect=document.createElement('div');rect.style.cssText='position:absolute;border:3px solid red;pointer-events:none;box-sizing:border-box;display:none';wrap.appendChild(rect);
 const msg=document.createElement('p');wrap.after(msg);let anchor=null;
 function paint(b){rect.style.display='block';rect.style.left=(100*b[0]/im.width)+'%';rect.style.top=(100*b[1]/im.height)+'%';rect.style.width=(100*(b[2]-b[0])/im.width)+'%';rect.style.height=(100*(b[3]-b[1])/im.height)+'%';msg.textContent='BBox đề xuất (pixel ảnh gốc): '+b.join(', ')}
 if(A[id]?.proposed_bbox)paint(A[id].proposed_bbox);
 img.style.cursor='crosshair';img.draggable=false;
 img.onclick=e=>{const r=img.getBoundingClientRect(),p=[Math.max(0,Math.min(im.width,Math.round((e.clientX-r.left)/r.width*im.width))),Math.max(0,Math.min(im.height,Math.round((e.clientY-r.top)/r.height*im.height)))];
 if(!anchor){anchor=p;msg.textContent='Đã chọn góc đầu '+p.join(', ')+'. Bấm góc đối diện để hoàn tất.';return}
 const b=[Math.min(anchor[0],p[0]),Math.min(anchor[1],p[1]),Math.max(anchor[0],p[0]),Math.max(anchor[1],p[1])];anchor=null;if(b[2]-b[0]<2||b[3]-b[1]<2){msg.textContent='BBox quá nhỏ, chọn lại hai góc.';return}update(id,'proposed_bbox',b);update(id,'bbox_status',card.gt_index===null?'missing':'adjust');paint(b)};
})}
'''
t=t.replace('function syncPolicy()',js+'\nfunction syncPolicy()')
(r/'lotus_review_followup.html').write_text(t.replace('__PAYLOAD__',json.dumps(d,ensure_ascii=False).replace('</','<\\/')))
md=copy.deepcopy(d)
for x in md['images']:x.pop('preview')
for x in md['cards']:x.pop('crop')
(r/'followup_manifest.json').write_text(json.dumps(md,ensure_ascii=False,indent=2)+'\n')
print('Followup:',len(chosen),'cards,',len(d['images']),'images')
