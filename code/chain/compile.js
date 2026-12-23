const solc=require('solc'),fs=require('fs');const src=fs.readFileSync('FedCore.sol','utf8');
const out=JSON.parse(solc.compile(JSON.stringify({language:'Solidity',sources:{'FedCore.sol':{content:src}},settings:{viaIR:true,evmVersion:'cancun',optimizer:{enabled:true,runs:200},outputSelection:{'*':{'*':['abi','evm.bytecode.object','evm.deployedBytecode.object']}}}})));
(out.errors||[]).forEach(e=>console.log(e.formattedMessage));const r={};for(const k in out.contracts['FedCore.sol']){const c=out.contracts['FedCore.sol'][k];r[k]={abi:c.abi,bin:c.evm.bytecode.object};console.log(k,c.evm.deployedBytecode.object.length/2,'bytes')}
fs.writeFileSync('build.json',JSON.stringify(r));
